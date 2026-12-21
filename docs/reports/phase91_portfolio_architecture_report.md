# OptionsLab — Phase 9.1 Architecture & Mathematical Design Report
# Portfolio Risk & Multi-Asset Analytics Architecture

**Mode:** Architecture & Mathematical Design Only (No Production Code Implemented)  
**Baseline Commit:** `63615d6c6edf23b4d23380cfa54c94a02d41fbcf` (`feat(risk): complete Phase 8 market data integration and public APIs`)  
**Branch / Remote Sync:** `master == origin/main == 63615d6c6edf23b4d23380cfa54c94a02d41fbcf`, clean working tree  
**Python / Stack Baseline:** Python `3.12.10`, Pydantic v2, strict pure-`Decimal` `core/` (`ADR-003`), `market_data/` infrastructure

---

## 1. Repository Baseline & Current Architecture Findings

### Verified Existing Foundation (Phases 1–8)
Inspection of the repository at `63615d6` confirms the following established contracts and architectural boundaries:

1. **Core Pure-`Decimal` Domain Boundary (`core/`, `ADR-003`):**
   - `core/` depends strictly on Python 3.12 stdlib (`decimal`, `fractions`, `random`, `datetime`, `math` unused in analytics except where already permitted) and `pydantic`. Zero `float` conversions or external numerical packages (`numpy`, `scipy`, `pandas`), UI (`streamlit`), persistence (`sqlalchemy`, `psycopg`), `config/`, or `market_data/` imports exist inside `core/`.
   - Core models use `ConfigDict(frozen=True, extra="forbid")` and strict `coerce_strict_decimal` / `validate_*` helpers (`core/validators.py`), trapping `InvalidOperation`, `DivisionByZero`, and `Overflow` inside isolated `localcontext()` scopes and rounding public outputs once to `CALCULATION_DECIMAL_PRECISION = 28` (`ROUND_HALF_EVEN`).
2. **Existing Single-Underlying Scope Limits:**
   - `OptionContract` (`core/models/option.py`) requires explicit positive `strike_price`, positive `multiplier`, ISO 4217 `currency`, `underlying_asset_id`, `expiration_date`, and `exercise_style`.
   - `Strategy` (`core/models/strategy.py`) enforces **single-underlying** (`leg.contract.underlying_asset_id == base_underlying`) and **single-currency** (`leg.contract.currency == base_currency`) consistency across all legs (`StrategyConsistencyError`, `CurrencyMismatchError`).
   - `StrategyGreeksSummary`, `ScenarioEvaluationResult`, `ScenarioGridResult`, `VarEsResult`, and `MonteCarloRiskResult` (`core/models/risk.py`, `core/models/scenario.py`, `core/risk.py`, `core/scenario.py`) calculate exact multi-leg Greeks, scenarios, Taylor P&L attribution, empirical/historical/parametric VaR & ES, and seeded Monte Carlo risk strictly for **one underlying asset in one currency**.
   - Existing Phase 8 resource caps in `core/models/risk.py` / `core/models/scenario.py`:
     - `MAX_STRATEGY_RISK_LEGS = 1_000`
     - `MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS = 1_000`
     - `MAX_HISTORICAL_LOSS_OBSERVATIONS = 25_000`
     - `MAX_MC_EXPIRY_PATHS = 50_000`, `MAX_MC_HORIZON_PATHS = 20_000`, `MAX_MC_TIME_STEPS = 1_000`, `MAX_MC_COMPUTE_OPS = 2_000_000`, `MAX_MC_CONFIDENCE_LEVELS = 50`
     - `MAX_SCENARIO_GRID_POINTS = 10_000`, `MAX_SCENARIO_AXIS_LENGTH = 10_000`
3. **Market Data & Config Boundaries (`market_data/`, `config/`):**
   - `MarketDataService` (`market_data/service.py`) provides policy-protected synchronous OHLCV, underlying quote, and option-chain retrieval plus `evaluate_historical_var_from_ohlcv` and `evaluate_strategy_scenarios_from_chain` (`ChainScenarioAnalysisResult`), keeping `provider_*` metadata separated from core calculations.
   - `AppSettings` (`config/settings.py`) already holds sanitized DB boundary fields (`db_host`, `db_port`, `db_name`, `db_user`, `SecretStr` `db_password`), though no persistence layer exists yet.

### Architectural Gap Addressed by Phase 9
Phase 8 cannot natively represent or aggregate:
- Portfolios holding multiple underlyings across multiple strategies AND ungrouped standalone `OptionPosition` lots AND multi-currency cash balances.
- Cross-currency FX conversion schedules and FX-asset joint valuation/risk.
- Cross-asset correlation/covariance estimation, timestamp alignment, and positive-semidefinite factorization.
- Coherent portfolio-level risk attribution (Marginal, Component, Incremental VaR/ES) and cross-asset diversification effects.

---

## 2. Portfolio Domain Architecture Proposal

### Why `OptionPosition` and `Strategy` Require Explicit Portfolio Wrappers
`OptionPosition` and `Strategy` cannot represent a portfolio directly because:
1. **No Portfolio Ownership or Disjointness Guarantee:** A portfolio holding both `Strategy` objects and individual `OptionPosition` objects must guarantee zero double-counting of the same leg lot across `strategies` and standalone positions.
2. **Missing Lifecycle State:** Real books hold partially unwound strategies, `CLOSED`, `EXPIRED`, `EXERCISED`, or `ASSIGNED` legs alongside `OPEN` legs. Mutating frozen `OptionPosition` / `Strategy` objects would violate Phase 1 immutability; explicit wrappers isolate lifecycle state cleanly.
3. **Single-Underlying `Strategy` Constraint:** Multi-asset portfolios span distinct `underlying_asset_id`s, currencies, multipliers, and settlement calendars, plus unencumbered/encumbered **cash balances** by currency.

### Proposed Immutable Domain Models (`core/models/portfolio.py`)

All models use `ConfigDict(frozen=True, extra="forbid")`, strict `Decimal` coercion (`<= MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS = 1_000`), UTC timestamps, and explicit domain exceptions (`DomainValidationError`, `CurrencyMismatchError`, `StrategyConsistencyError`, `RiskConsistencyError`, `RiskResourceLimitError`).

1. **`PortfolioPositionStatus` (New Enum in `core/enums.py`):**
   - `OPEN`, `CLOSING`, `EXPIRED`, `EXERCISED`, `ASSIGNED`, `CLOSED`.
   - Forward MTM valuation, Greeks, VaR/ES, and stress scenarios include strictly `OPEN` positions (excluding non-`OPEN` historical records while counting `inactive_position_count` transparently).

2. **`PortfolioPosition`:**
   - Fields: `portfolio_position_id: str`, `portfolio_id: str`, `position: OptionPosition`, `parent_strategy_id: str | None = None`, `lifecycle_status: PortfolioPositionStatus = PortfolioPositionStatus.OPEN`, `opened_at: datetime`, `closed_at: datetime | None = None`, `book_tag: str | None = None`, `provenance: str | None = None`, `metadata: Mapping[str, str]`.
   - Invariants: `closed_at >= opened_at` when present; `lifecycle_status == OPEN` forbids `closed_at` unless `None`; `position.created_at <= opened_at` (or validated UTC); `position.contract.currency == position.currency`.

3. **`PortfolioStrategy`:**
   - Fields: `portfolio_strategy_id: str`, `portfolio_id: str`, `strategy: Strategy`, `member_positions: tuple[PortfolioPosition, ...]`, `lifecycle_status: PortfolioPositionStatus = PortfolioPositionStatus.OPEN`, `opened_at: datetime`, `closed_at: datetime | None = None`, `provenance: str | None = None`.
   - Invariants:
     - **1-to-1 Bijection with `Strategy.legs`:** `len(member_positions) == len(strategy.legs)`. Each `member_positions[i]` has `parent_strategy_id == portfolio_strategy_id`, `portfolio_id == self.portfolio_id`, and exact equality on `contract`, `direction`, `quantity`, `entry_premium`, and `transaction_cost` with `strategy.legs[i]`.
     - If `lifecycle_status == CLOSED/EXPIRED`, all `member_positions` must be inactive; `OPEN` strategies require at least one `OPEN` member position (note: partial unwinds emit a new immutable `PortfolioStrategy` revision with the open active legs rather than silently drifting from `Strategy.legs`).

4. **`PortfolioCashBalance` & `FxRateQuote` / `FxConversionTable`:**
   - `PortfolioCashBalance`: `currency: str`, `amount: Decimal` (signed: positive cash or negative margin borrowing), `as_of: datetime`, `source: str | None = None`, `is_margin_collateral: bool = False`. Zero duplicate `currency` entries allowed unless disaggregated by distinct `account_bucket` (preferring unique per-currency aggregate in `Portfolio`).
   - `FxRateQuote`: `base_currency: str` (`c`), `quote_currency: str` (`portfolio.base_currency`), `rate: Decimal` (`> 0`, units of `portfolio.base_currency` per `1` unit of `base_currency`), `as_of: datetime`, `quality_status: DataQualityStatus`, `source: str`. Self-pair (`CCY/CCY`) must have `rate == Decimal("1")`; missing non-base currency raises `MissingRiskMarketDataError` (never guessed or defaulted to `1.0`).

5. **`Portfolio` (Root Aggregate):**
   - Fields: `portfolio_id: str`, `name: str`, `base_currency: str`, `as_of: datetime`, `assets: tuple[UnderlyingAsset, ...]`, `standalone_positions: tuple[PortfolioPosition, ...]`, `strategies: tuple[PortfolioStrategy, ...]`, `cash_balances: tuple[PortfolioCashBalance, ...] = ()`, `metadata: Mapping[str, str]`.
   - Invariants enforced at construction:
     - Non-empty book (`len(standalone_positions) + len(strategies) + len(cash_balances) >= 1`).
     - **Unique Asset Identity & Canonical Ordering:** Every `UnderlyingAsset.asset_id` in `assets` is unique; every contract's `underlying_asset_id` must appear in `assets`, and **`contract.currency == asset.currency`** strictly (rejecting quanto/cross-currency strikes with `CurrencyMismatchError`). Canonical asset ordering: `ordered_asset_ids = tuple(sorted(a.asset_id for a in assets))`.
     - **Strict Ownership & Zero Duplication:** All `standalone_positions` require `parent_strategy_id is None` and `portfolio_id == self.portfolio_id`. Across `standalone_positions` union `strategies[*].member_positions`, every `portfolio_position_id` AND underlying `OptionPosition.position_id` must be strictly unique (`RiskConsistencyError` on duplicate/overlapping leg). All `strategies[*].portfolio_strategy_id` and `Strategy.strategy_id` must be unique.
     - **Deterministic Aggregation:** No assumption that a portfolio is only strategies; `standalone_positions` and `strategies` are first-class disjoint peers.

6. **`PortfolioAssetExposure`:**
   - Local currency + `base_currency`: `asset_id`, `symbol`, `local_currency`, `fx_rate_to_base`, `spot_price`, `active_strategy_count`, `active_position_count`, `net_contract_quantity_signed`, `gross_contract_quantity`, `market_value_local`, `market_value_base`, `net_initial_cash_flow_local`, `unrealized_pnl_base`, `net_delta_local`, `net_gamma_local`, `net_theta_local`, `net_vega_local`, `net_rho_local`, `dollar_delta_base` (`net_delta_local * spot_price * fx_rate_to_base`), `vega_base`, `theta_base`, `rho_base`, `gross_notional_concentration_share`, `standalone_var_base`, `standalone_es_base`.

7. **`PortfolioCurrencyExposure`:**
   - `currency`, `fx_rate_to_base`, `option_market_value_local`, `cash_balance_local`, `total_exposure_local`, `option_market_value_base`, `cash_balance_base`, `total_exposure_base`, `fx_delta_base_per_unit_fx` (`total_exposure_local`), `fx_one_percent_sensitivity_base` (`0.01 * total_exposure_base`), `vega_base`, `theta_base`, `rho_base`.

8. **`PortfolioValuation`:**
   - `portfolio_id`, `base_currency`, `valuation_timestamp`, `active_position_count`, `inactive_position_count`, `option_market_value_base`, `cash_balance_base`, `total_equity_base` (`option_market_value_base + cash_balance_base`), `total_net_initial_cash_flow_base`, `total_unrealized_pnl_base` (`option_market_value_base + total_net_initial_cash_flow_base`), `asset_exposures: tuple[PortfolioAssetExposure, ...]`, `currency_exposures: tuple[PortfolioCurrencyExposure, ...]`, `total_dollar_delta_base`, `total_vega_base`, `total_theta_base`, `total_rho_base` (**explicitly omitting raw cross-asset share-delta sums**, which are dimensionally invalid across heterogeneous underlyings), `fx_quotes_used: tuple[FxRateQuote, ...]`, `estimation_flags`, `assumptions`.

9. **`PortfolioRiskContribution`:**
   - `component_kind: PortfolioComponentKind` (`POSITION`, `STRATEGY`, `ASSET`, `CURRENCY`, `RISK_FACTOR`), `component_id: str`, `currency: str`, `standalone_var: Decimal | None`, `standalone_es: Decimal | None`, `marginal_var: Decimal | None`, `marginal_es: Decimal | None`, `component_var: Decimal | None`, `component_es: Decimal | None`, `incremental_var: Decimal | None`, `incremental_es: Decimal | None`, `pct_of_portfolio_var: Decimal | None`, `pct_of_portfolio_es: Decimal | None`, `diversification_benefit_es: Decimal | None`.

10. **`PortfolioRiskSummary`:**
    - `portfolio_id`, `base_currency`, `methodology: RiskMethodology`, `confidence_level`, `horizon: RiskHorizon`, `include_cash_in_fx_risk: bool`, `portfolio_var_loss: Decimal`, `portfolio_es_loss: Decimal`, `undiversified_asset_var_sum: Decimal | None`, `undiversified_asset_es_sum: Decimal | None`, `diversification_benefit_var: Decimal | None`, `diversification_benefit_es: Decimal | None`, `diversification_ratio: Decimal | None` (`portfolio_var / undiversified_asset_var_sum` when sum `> 0`), `es_allocation_residual: Decimal | None`, `var_allocation_residual: Decimal | None`, `hhi_risk_concentration: Decimal | None`, `contributions: tuple[PortfolioRiskContribution, ...]`, `metadata: RiskResultMetadata`.

11. **`PortfolioScenarioResult`:**
    - `scenario_id`, `portfolio_id`, `base_currency`, `scenario_kind: PortfolioScenarioKind` (`DETERMINISTIC_SHOCK`, `HYPOTHETICAL_STRESS`, `HISTORICAL_CRISIS_REPLAY`), `has_statistical_probability: bool = False`, `baseline_total_equity_base`, `shocked_total_equity_base`, `portfolio_mtm_pnl_base`, `local_mtm_pnl_in_base`, `fx_translation_pnl_base`, `fx_mtm_cross_pnl_base`, `liquidity_slippage_penalty_base: Decimal = Decimal("0")`, `asset_results`, `currency_results`, `estimation_flags`, `assumptions`.

12. **`PortfolioRiskReport`:**
    - Comprehensive immutable report combining `portfolio_id`, `valuation: PortfolioValuation`, `risk_summaries: tuple[PortfolioRiskSummary, ...]`, `stress_results: tuple[PortfolioScenarioResult, ...]`, `covariance_diagnostics: CovarianceDiagnostics | None`, `input_snapshot_hash: str`, `config_hash: str`, `generated_at: datetime`, `code_version: str`, `limitations: tuple[str, ...]`.

---

## 3. Multi-Asset Risk-Factor & Covariance Matrix Architecture

### Typed Risk-Factor Representation
Every risk factor has an immutable composite key `RiskFactorKey(factor_type: RiskFactorType, target_id: str, quote_currency: str | None = None, tenor_bucket: str | None = None)`:
- `SPOT_LOG_RETURN`: `ln(S_{a,t}/S_{a,t-1})`, `target_id = asset_id` (required for every active underlying).
- `IMPLIED_VOL_CHANGE`: parallel volatility shift $\Delta\sigma_a$ per `asset_id` (or explicit `(asset_id, tenor_bucket)`).
- `INTEREST_RATE_CHANGE`: parallel rate shift $\Delta r_c$ per unique `currency`.
- `FX_LOG_RETURN`: `ln(FX_{c,t}/FX_{c,t-1})` per **non-base** currency (`c != portfolio.base_currency`). Base currency FX return is identically `0` and excluded from stochastic factors.

### Covariance & Correlation Matrix Specification (`CovarianceMatrixSpec`)
1. **Deterministic Ordering:** Factors are stored as `factors: tuple[RiskFactorKey, ...]` sorted strictly lexicographically by `(factor_type.value, target_id, tenor_bucket or "")`. Matrix rows/columns `0..K-1` bind strictly by index to `factors`.
2. **Dimensions & Symmetry:** Exact $K \times K$ square matrix (`1 <= K <= MAX_RISK_FACTORS`). Symmetry requires $|\Sigma_{ij} - \Sigma_{ji}| \le \tau_{\text{sym}} = 10^{-18} \cdot \max(1, |\Sigma_{ij}|, |\Sigma_{ji}|)$; asymmetric inputs beyond $\tau_{\text{sym}}$ fail fast with `RiskConsistencyError`. Diagonal entries must satisfy $\Sigma_{ii} \ge 0$ (`> 0` for non-constant stochastic factors; exact zero variance factors allowed cleanly when flagged).
3. **Missing Correlation Policy:** **Missing correlations or missing covariance entries are NEVER silently replaced with zero.** Any missing off-diagonal `(i, j)` pair raises `MissingRiskMarketDataError`.
4. **Correlation Estimation Methodology, Frequency & Lookback Alignment:**
   - Supports **Equal-Weighted Sample Covariance** $\Sigma_{ij} = \frac{1}{T - 1}\sum_{t=1}^T (r_{i,t} - \bar{r}_i)(r_{j,t} - \bar{r}_j)$ and **EWMA** (RiskMetrics $\lambda \in (0, 1)$, explicit normalized weights $w_t = \frac{(1-\lambda)\lambda^{T-t}}{1-\lambda^T}$, optional zero-mean or demeaned flag).
   - **Temporal Alignment Rule (`AlignmentPolicy`):** Multi-asset return series **must not** use pairwise deletion on mismatched timestamps (which produces indefinite matrices). Requires either `EXACT_UTC_TIMESTAMP_INTERSECTION` or explicit `TRADING_DATE_CUTOFF` with documented close-lag warning (`RiskEstimationFlag.CROSS_TIMEZONE_ALIGNMENT`) and explicit `max_gap_policy = REJECT` by default.
   - **Minimum Observations:** For non-collinear $K$-factor estimation, $T_{\text{obs}} \ge \max(K + 5, \text{config.min\_observations})$ (default `min_observations >= 60` for daily data, configurable explicitly); $T_{\text{obs}} \le K$ forces rank deficiency (`SINGULAR_COVARIANCE_MATRIX` diagnostic or rejection under strict mode).
   - **Stale Market Data:** Reject any asset/FX bar with `SUSPECT`/`PARTIAL`/`INDICATIVE` unconditionally; reject `STALE` unless `allow_stale_quotes=True` (emitting `STALE_INPUT_ALLOWED` flag and warning).

### PSD Requirements & Factorization Comparison (Cholesky vs Alternatives)
Real multi-asset covariance matrices can be **positive-semidefinite (PSD) but singular** (e.g., an index ETF + futures/basket components, triangular FX rates `EURUSD`, `USDINR`, `EURINR`, duplicate/collinear proxies, or zero-vol constant cash/rate series) or suffer tiny negative roundoff eigenvalues $\approx -10^{-25}$:
- **Standard Unpivoted Cholesky ($L L^T = \Sigma$):** Fails via `DivisionByZero` or `InvalidOperation` (`sqrt(< 0)`) when $\lambda_{\min} \le 0$. Unsuitable alone.
- **Selected Hybrid Pure-`Decimal` Factorization (`prec >= 58`):**
  1. **Complete-Pivoted Cholesky ($P \Sigma P^T = L L^T$):** At step $k$, pivots the largest remaining diagonal $d_{\max}$. Stops cleanly with rank $r \le K$ when $d_{\max} \le \tau_{\text{rank}} = 10^{-22} \cdot \text{trace}(\Sigma)/K$, producing a rectangular factor $B \in \mathbb{R}^{K \times r}$ (`Z_corr = B Z_indep`) even for singular PSD matrices! Rejects immediately if any remaining pivot drops below $-\tau_{\text{indef}} = -10^{-16} \cdot \max(\text{diag}(\Sigma))$ (truly indefinite matrix -> `RiskCalculationError` / `RiskConsistencyError`). Cost: $\le K^3 / 3$ operations.
  2. **Symmetric Jacobi Eigendecomposition ($Q \Lambda Q^T = \Sigma$, $K \le 60$ diagnostic fallback / spectral mode):** Computes exact eigenvalues $\lambda_1 \ge \dots \ge \lambda_K$ and spectral condition number $\kappa_2 = \lambda_1 / \lambda_r$, used cleanly when `validate_spectrum=True` or when user opts into explicit nearest-PSD clipping (`HIGH_CONDITION_NUMBER_COVARIANCE` / `PSD_PROJECTION_APPLIED` flags — never silently converting genuinely negative correlation matrices like `[-1, 1]` violations with $\lambda_{\min} < -\tau_{\text{indef}}$!).

---

## 4. Multi-Currency & Aggregation Mathematical Definitions

### Strict Local Valuation Rule (Avoiding Composite/Quanto Error)
Every option contract in OptionsLab specifies `strike_price` in `contract.currency` (`asset.currency == contract.currency`). Therefore:
- Under ANY horizon state $s$ with simulated local spot $S_{a,s}$, volatility $\sigma_{i,s}$, rate $r_{c,s}$, and FX rate $FX_{c,s}$ (units of `base_currency` per 1 unit of `c`):
  1. Revalue options **strictly in local currency `c`** via Phase 4/2 `calculate_bsm_contract_price` / `calculate_contract_expiry_payoff` (never multiplying strike or spot statically by FX before BSM).
  2. Translate local MTM value (plus local cash balance / settled expiry cash flows) to `base_currency` via $FX_{c,s}$:
     $$V_{\text{base}, s} = \sum_{c} FX_{c,s} \cdot V_{\text{local}, c, s}$$
  3. **Exact Base-Currency Scenario P&L Decomposition Identity:**
     $$\Delta V_{\text{base}} = V_{\text{base}, s} - V_{\text{base}, 0} = \sum_{c} \Big[ \underbrace{FX_{c,0}(V_{\text{local},c,s} - V_{\text{local},c,0})}_{\text{Local MTM P\&L in Base}} + \underbrace{(FX_{c,s} - FX_{c,0}) V_{\text{local},c,0}}_{\text{FX Translation P\&L}} + \underbrace{(FX_{c,s} - FX_{c,0})(V_{\text{local},c,s} - V_{\text{local},c,0})}_{\text{FX}\times\text{Local MTM Cross Term}} \Big]$$
     Full-revaluation scenarios, Historical VaR, and Multi-Factor Monte Carlo preserve all three terms identically.

### Aggregation Hierarchy & Diversification
1. **Position-Level Valuation & Risk:** Reuses Phase 4/5/8 per-contract valuation & `OptionPosition` scaling (`signed_exposure_units = direction_sign * quantity * multiplier`), computing standalone position MTM and standalone position VaR/ES.
2. **Strategy-Level Valuation & Risk:** Wraps `PortfolioStrategy.strategy` via Phase 8 `calculate_strategy_greeks`, `evaluate_strategy_scenario`, `calculate_historical_var_es`, and `calculate_monte_carlo_var_es`.
3. **Underlying-Level Aggregation (`PortfolioAssetExposure`):** Aggregates all active `OPEN` positions/strategies sharing `asset_id` in local currency and converted to `base_currency`, emitting **Standalone Asset VaR/ES** ($\text{VaR}_a$). Note: `Delta` is summed cleanly within one underlying (`net_delta_local`), and converted across underlyings strictly as **currency dollar-delta** $FX_{c(a),0} S_{0,a} \Delta_{a}$.
4. **Currency-Level Aggregation & Cash Separation:** Sums option MTM (`V_options,local`) separately from `PortfolioCashBalance` (`Cash_local`), isolating FX exposure across the net currency book.
5. **Portfolio Risk vs. Undiversified Sum:**
   - **Never** sum standalone VaRs/ESs as Portfolio VaR/ES.
   - Define exact **Diversification Benefit**: $\text{DB}_{\text{ES}} = \left(\sum_{a} \text{ES}_a^{\text{standalone}}\right) - \text{ES}_{\text{portfolio}}$, and `diversification_ratio` $= \text{ES}_{\text{portfolio}} / \sum_{a} \text{ES}_a^{\text{standalone}}$ (and analogously for VaR, noting VaR is non-subadditive in general so $\text{DB}_{\text{VaR}}$ can theoretically be negative on pathological tail portfolios!).

---

## 5. Portfolio VaR, Expected Shortfall & Risk Attribution

Loss sign convention follows Phase 8 strictly: $L = V_{\text{base},0} - V_{\text{base},h} = -\text{PnL}_{\text{MTM, base}}$ (excluding historical entry premiums/fees from forward MTM VaR/ES; negative losses denote profitable tails and are never clamped to zero). Confidence levels enforce $0 < \alpha < 1$.

### 1. Portfolio Methodologies
1. **Portfolio Historical Simulation (`calculate_portfolio_historical_var_es`):**
   - Requires aligned multi-asset + FX return matrix across $N$ historical dates/windows (non-overlapping default or flagged overlapping).
   - For each historical scenario $j = 1 \dots N$, maps historical spot factors $S_{a,j} = S_{a,0} (P_{a,\text{end}}/P_{a,\text{start}})$ (or $\exp(r_{S,a,j})$), FX factors $FX_{c,j} = FX_{c,0} (FX_{c,\text{end}}/FX_{c,\text{start}})$, and optional aligned $\Delta\sigma, \Delta r$, revalues EVERY active position via Phase 4 BSM (or Phase 2 expiry settlement when $h_{\text{cal}} == T_i$) in local currency, translates to base currency, sums $L_j = \sum_i L_{i,j}$, and computes $\text{VaR}_\alpha$ and $\text{ES}_\alpha$ via Phase 8 `compute_empirical_var_es` (`EMPIRICAL_LOWER` or `LINEAR_TYPE_7`).
   - **Limitation:** Rejects $h_{\text{cal}} > \min_i T_i$ with `RiskConsistencyError` because single-horizon empirical returns do not specify intermediate settlement timestamps $t_k < h_{\text{cal}}$.
   - **Coherence:** **Portfolio ES is coherent** (monotonic, subadditive, positively homogeneous, translation invariant); **Historical VaR is NOT coherent** (fails subadditivity on non-linear option tails).

2. **Portfolio Parametric Delta-Normal (`calculate_portfolio_parametric_delta_normal_var_es`):**
   - Constructs portfolio factor sensitivity vector $g \in \mathbb{R}^K$ in `base_currency` across active holdings (spot dollar-deltas $FX_0 S_0 \Delta_a$, currency FX sensitivities $FX_0 V_{\text{local},c}$, plus optional Vega/Rho factor sensitivities when included in $\Sigma$) and physical factor drift $\mu_p$.
   - Computes horizon linear-Gaussian loss variance $\sigma_p^2 = h_{\text{vol}} \, g^T \Sigma g$ inside isolated `prec >= 58` context:
     $$\text{VaR}_\alpha = -\mu_p h_{\text{vol}} + z_\alpha \sigma_p, \qquad \text{ES}_\alpha = -\mu_p h_{\text{vol}} + \frac{\phi(z_\alpha)}{1-\alpha} \sigma_p$$
     where $z_\alpha = \Phi^{-1}(\alpha)$ uses Phase 8 pure-`Decimal` `_inv_norm_cdf_working`.
   - Enforces strict interior horizon $h < \min_i T_i$ (`RiskConsistencyError` on $\ge$), emits `NON_LINEAR_GAMMA_OMITTED` and (for multi-currency books) `FX_CROSS_TERM_OMITTED`.
   - **Coherence:** Subadditive *within* the linear-Gaussian model approximation, but invalidates non-linear option tails cleanly under large spot/vol moves (never trusted alone for short-gamma portfolios).

3. **Multi-Factor Portfolio Monte Carlo (`calculate_portfolio_monte_carlo_var_es`):**
   - Reuses & generalizes Phase 8 Stage 8.5 `_generate_dyadic_uniforms(seed, ...)` (`rng.getrandbits(64)` -> $(2b+1)/2^{65}$, antithetic $(+Z, -Z)$), `_inv_norm_cdf_mc` / `_inv_norm_cdf_working`, `_exp_working`, and `_scaled_two_pass_mean_std_se`.
   - At each unique sorted event time $0 < t_1 < \dots < t_M = h_{\text{cal}}$ across ALL portfolio option expirations (`_build_mc_event_schedule` generalized to portfolio scope):
     - Draws independent standardized normal vector $Z_{\text{indep}} \in \mathbb{R}^r$, maps to correlated factor vector $Z_{\text{corr}} = B Z_{\text{indep}}$ (`prec >= 58`), and advances all equity spots AND FX rates via correlated GBM steps $X_{t+\Delta t} = X_t \exp((\mu_X - \frac{1}{2}\sigma_X^2)\Delta t + \sigma_X \sqrt{\Delta t} \, Z_{\text{corr}})$ (supporting physical drifts $\mu_a, \mu_{\text{FX}}$; emitting `PHYSICAL_DRIFT_ASSUMED_ZERO` when configured zero).
     - Settles matured contracts at exact $t_k == T_i$ in local currency via Phase 2 expiry payoff, compounds local settlement cash to $h_{\text{cal}}$ at `risk_free_rate`, revalues surviving legs once at $h_{\text{cal}}$ via Phase 4 BSM, includes FX revaluation on cash balances when enabled, and converts to `base_currency`.
   - **Coherence:** **Monte Carlo ES is coherent** across arbitrary non-linear payoffs, multi-expiry calendars, and FX cross-terms; **Monte Carlo VaR is NOT coherent**.

### 2. Risk Attribution Formulas & Coherence
- **Component ES (Historical & Monte Carlo — Exact Discrete Euler Identity):**
  Under `EMPIRICAL_LOWER` on sorted portfolio losses $L_{(1)} \le \dots \le L_{(N)}$ ($k^* = \lceil \alpha N \rceil$) with Acerbi–Tasche weights $\omega_{k^*} = \frac{k^* - \alpha N}{(1-\alpha)N}$, $\omega_j = \frac{1}{(1-\alpha)N}$ ($j > k^*$), and exact scenario component additivity $L_{(j)} = \sum_{i} L_{i,(j)}$:
  $$\text{CES}_i = \sum_{j=k^*}^N \omega_j L_{i,(j)}, \qquad \sum_{i} \text{CES}_i = \text{ES}_\alpha \quad (\text{exact up to 28-digit rounding!})$$
  Marginal ES equals $\text{CES}_i / w_i$ (for scaled position/strategy quantity/weight $w_i$). Tie handling averages component losses identically across tied scenario loss groups at $k^*$ to remain permutation-invariant.
- **Component VaR / ES (Parametric Delta-Normal — Exact Analytical Euler Identity):**
  $$\text{CVaR}_i = -\mu_i h + z_\alpha \frac{g_i (\Sigma g)_i}{\sigma_p}, \qquad \text{CES}_i = -\mu_i h + \frac{\phi(z_\alpha)}{1-\alpha} \frac{g_i (\Sigma g)_i}{\sigma_p}, \qquad \sum_i \text{CVaR}_i = \text{VaR}_\alpha$$
- **Empirical VaR Attribution Caveat:** Discrete order-statistic Component VaR ($L_{i,(k^*)}$) is sample-noisy and not smooth under weight bumps; Stage 9.5 provides tie-averaged $\text{CVaR}_i$ with explicit `var_allocation_residual` (`NON_EXACT_EMPIRICAL_VAR_ALLOCATION` flag if non-zero) and elevates **Incremental VaR/ES** ($\text{IVaR}_i = \text{VaR}(P) - \text{VaR}(P \setminus \{i\})$ via exact leave-one-out portfolio revaluation on the identical simulation/historical scenarios) alongside **Exact Component ES**.
- **Negative Contributions:** $\text{CES}_i < 0$ or $\text{IVaR}_i < 0$ occurs legitimately when component $i$ acts as a **portfolio hedge** (its scenario losses are negative—i.e., gains—during the portfolio's worst $(1-\alpha)$ tail scenarios, such as long protective puts or inverse FX exposure). Standalone VaR/ES remains positive while marginal/component risk is negative.

---

## 6. Portfolio Stress Testing Architecture

All stress tests execute via **full portfolio revaluation** (independent of Gaussian covariance assumptions) and set `has_statistical_probability = False` explicitly so hypothetical losses are never misread as statistical quantiles:

1. **Broad Market Crash:** Uniform negative relative spot shocks (e.g., `-15%`, `-30%`) paired with synchronized vol surge (`+0.15` to `+0.30` absolute IV) and optional flight-to-safety rate drop.
2. **Idiosyncratic Single-Underlying Shock:** Deep shock on one `asset_id` (`-25%` / `+25%`, IV spike) holding other assets fixed or shocked separately via explicit `PortfolioStressSpec`.
3. **Correlation Breakdown Stress:** Stress-specific correlation/scenario override forcing $\rho_{ij} \to +0.99$ (all hedges/diversifiers moving adversely together) or explicit **hedge-failure flip** ($\rho_{\text{hedge}} \to -1.0$ vs expected). Tested explicitly by re-running correlated shocks OR worst-combination adversarial vertex corner shocks across active assets without assuming normal joint dependence.
4. **Volatility Term-Structure & Smile Spike:** Per-asset/per-expiry IV jumps (short-dated vs long-dated inversion).
5. **Parallel & Non-Uniform Interest-Rate Shocks:** Per-currency `bps` or decimal rate shifts ($\Delta r_c$).
6. **FX Regime / Currency Crisis Shocks:** Direct shocks to non-base FX pairs (`+20%` / `-20%`) verifying local-vs-FX cross-term impact cleanly.
7. **Liquidity Deterioration / Spread-Widening Haircut:** Explicit modeled exit-cost slippage $\sum_i |q_i| \cdot m_i \cdot h_{\text{liq},i}$ (half-spread widening / haircut per unit) reported in `liquidity_slippage_penalty_base` separately from BSM fair value so theoretical MTM stays cleanly separated from liquidation friction.
8. **Combined Multi-Factor & Historical Crisis Replay:** Replays explicit named historical windows (e.g., March 2020 COVID shock, October 2008, Feb 2018 Volmageddon) using observed multi-asset spot, IV, rate, and FX changes directly from historical snapshots without parametric assumptions.

---

## 7. Data, Persistence & Audit Trail Boundaries

Phase 9.1 implements **zero database code** (matching Section 13), while defining clean repository/boundary interfaces for post-Phase 9 storage (`storage/` or `persistence/` outside `core/` and using `config/settings.py` `db_*` credentials):
- **`PortfolioSnapshotRecord` & Serialization:** Every domain model (`Portfolio`, `PortfolioValuation`, `PortfolioRiskSummary`, `PortfolioScenarioResult`, `PortfolioRiskReport`) natively supports frozen Pydantic v2 `model_dump_json()` and deterministic canonical reconstruction (`model_validate_json()`).
- **Reproducibility & Audit Metadata:** `PortfolioRiskReport` captures `input_snapshot_hash` (canonical SHA-256 over ordered normalized portfolio, spot, chain/context, FX, and covariance inputs), `config_hash`, `seed`, `calculated_at` (UTC), and `code_version`.
- **Future Persistence Protocols (`persistence/protocols.py`, outside `core/`):**
  - `PortfolioRepository` (`save_portfolio`, `get_portfolio(portfolio_id, as_of)`)
  - `MarketSnapshotRepository` (`save_market_snapshot`, `get_historical_aligned_panel`)
  - `RiskReportRepository` (`save_report`, `get_report(report_id)`, `list_reports_by_hash`)
- Data versioning: Append-only immutable snapshots keyed by `(portfolio_id, as_of, snapshot_hash)`; never overwrite historical valuation records in place.

---

## 8. Resource Limits & Pure-`Decimal` Performance Assessment

### Proposed Phase 9 Constants (`core/models/portfolio.py` / `core/models/risk.py`)
- `MAX_PORTFOLIO_POSITIONS: int = 1_000` (sum of active standalone + strategy member positions)
- `MAX_PORTFOLIO_STRATEGIES: int = 250`
- `MAX_PORTFOLIO_ASSETS: int = 50`
- `MAX_PORTFOLIO_CURRENCIES: int = 20`
- `MAX_RISK_FACTORS: int = 100` (with `MAX_SPECTRAL_DIAG_FACTORS: int = 60` for optional Jacobi eigendecomposition)
- `MAX_ALIGNED_OBSERVATIONS: int = 25_000` (matching `MAX_HISTORICAL_LOSS_OBSERVATIONS`)
- `MAX_PORTFOLIO_MC_PATHS: int = 10_000` (default budget-safe horizon MC cap)
- `MAX_PORTFOLIO_MC_OP_BUDGET: int = 2_000_000` (`num_paths * event_steps * factors` pre-checked BEFORE allocation/sampling)
- `MAX_PORTFOLIO_MC_REVAL_OPS: int = 200_000` (`num_paths * active_positions` BSM evaluations)
- `MAX_PORTFOLIO_SCENARIO_POINTS: int = 1_000` (multi-asset stress grid cap so `scenarios * active_positions` stays bounded)

### Pure-`Decimal` Compute Feasibility & Escalation Boundary
- **Feasible in pure `Decimal` (`prec >= 58`):**
  - Portfolio valuation, cross-asset Greeks, currency exposure, deterministic multi-factor scenarios (`<= 1,000` points), Historical Simulation (`N <= 5,000` aligned dates across `<= 50` assets / `<= 200` positions), Complete-Pivoted Cholesky (`K <= 100`: `<= 333K` ops, sub-second), and Portfolio Monte Carlo (`num_paths <= 2,000` across moderate multi-asset option books `<= 10–15s`, reusing Phase 8's `_inv_norm_cdf_mc` fast path).
- **Explicit Boundary / Trade-off:** Pure Python `Decimal` BSM evaluation (due to arbitrary-precision exponential/tail CDF calls) costs ~`0.1–0.3 ms` per option valuation at `prec=58`. Evaluating `20,000` paths $\times$ `500` active options ($10^7$ BSM calls) in pure `Decimal` would exceed `1,000+` seconds and trigger timeouts. Pre-execution `MAX_PORTFOLIO_MC_REVAL_OPS = 200_000` prevents DoS while keeping pure `Decimal` determinism intact. Any future Phase 10+ requirement for `50,000+` path real-time portfolio MC over hundreds of contracts would require an **explicit opt-in `NumPy`/`float64` boundary adapter** (per `ADR-003` Amendment Section 4) verified against pure-`Decimal` reference runs.

---

## 9. Proposed Phase 9 Stage Breakdown

| Stage | Scope & Modules | Justification |
| :--- | :--- | :--- |
| **9.1** | Architecture, mathematical proofs & dual audits (`docs/reports/phase91_portfolio_architecture_report.md`) | Design-only gate (this report). |
| **9.2** | Portfolio domain enums (`PortfolioPositionStatus`, `PortfolioComponentKind`, `PortfolioScenarioKind`, `RiskFactorType`), exceptions & immutable domain models (`core/models/portfolio.py`, `core/enums.py`, `core/models/__init__.py`) | Locks disjoint ownership, cash/FX contracts, asset ordering, and resource bounds before math code. |
| **9.3** | Pure-`Decimal` covariance, correlation, Complete-Pivoted Cholesky & Jacobi PSD engine (`core/covariance.py`) + multi-asset timestamp alignment helpers (`market_data/alignment.py`) | Isolates matrix algebra (`core/`) cleanly from multi-asset time-series alignment (`market_data/`) avoiding ragged/timezone lookahead bugs. |
| **9.4** | Portfolio valuation, local-then-FX translation, dollar-delta Greeks & deterministic cross-asset scenario decomposition (`core/portfolio_risk.py`) | Reuses Phase 2/4/5/8 per-leg/strategy math; proves exact `local + FX + cross == base` identity. |
| **9.5** | Portfolio Historical VaR/ES, Parametric Delta-Normal, Multi-Factor Monte Carlo & exact Component ES / Incremental VaR/ES attribution (`core/portfolio_risk.py`) | Reuses Stage 9.3 Cholesky + Phase 8 empirical/MC primitives; adds coherent attribution & diversification metrics. |
| **9.6** | Portfolio Stress Testing (`PortfolioStressSpec`, liquidity haircuts, correlation breakdown, crisis replay) + `MarketDataService` portfolio integration & future persistence protocol boundaries (`market_data/service.py`) | Connects live/mock multi-asset quotes, option chains, OHLCV, and FX feeds to portfolio analytics cleanly. |
| **9.7** | Top-level exports (`core/__init__.py`, `market_data/__init__.py`), E2E integration tests, docs updates, Independent Audits & Phase 9 closure | Full regression, AST boundary, typing, and final phase verification. |

*(Refinement from generic outline: splitting multi-asset timestamp alignment in `market_data/` from pure-`Decimal` matrix math in `core/covariance.py` preserves `core/` purity and directly closes ragged-series timezone bugs cleanly in Stage 9.3.)*

---

## 10. Independent Design Audits

### Independent Audit #1
Examined all 12 required audit dimensions across the initial Phase 9.1 architecture draft:

| Finding ID | Severity | Dimension | Exact Failure Scenario & Impact | Remediation Applied |
| :--- | :--- | :--- | :--- | :--- |
| **A1-C01** | **Critical** | Multi-Currency & FX Math | Translating spot statically (`S_base = S * FX`) before BSM turns vanilla options into invalid composite/quanto options with shifted effective strikes; omitting FX-asset correlation and $\Delta FX \cdot \Delta V_{\text{local}}$ cross-term biases multi-currency VaR. | Mandated strictly **local-currency valuation followed by $FX_{c,s}$ translation**; rejected cross-currency underlying/contract strikes (`CurrencyMismatchError`); placed non-base FX log-returns directly inside joint factor covariance; added exact `local + FX + cross` identity & parametric `FX_CROSS_TERM_OMITTED` flag. |
| **A1-H01** | **High** | Position Ownership & Cash | Adding a `PortfolioStrategy` AND one of its legs in `standalone_positions` doubles Greek/VaR exposure silently; omitting `PortfolioCashBalance` from FX factors ignores FX risk on foreign currency cash. | Enforced globally unique `(portfolio_position_id, OptionPosition.position_id)` and 1-to-1 bijection between `Strategy.legs` and `PortfolioStrategy.member_positions`; separated explicit `PortfolioCashBalance` currency FX risk from option forward MTM. |
| **A1-H02** | **High** | Correlation & Stale Market Data | Computing pairwise-deletion correlation across NSE/NYSE/FX ragged closes produces **non-PSD matrices** and **timezone lookahead correlation**; stale/suspended series corrupt covariance. | Banned pairwise deletion; mandated explicit `AlignmentPolicy` (`EXACT_UTC_TIMESTAMP_INTERSECTION` or documented `TRADING_DATE_CUTOFF` with lag flag) + unconditional rejection of `SUSPECT`/`PARTIAL`/`INDICATIVE` bars + minimum observation check `T_obs >= max(K + 5, min_observations)`. |
| **A1-H03** | **High** | Phase 8 Multi-Expiry Compatibility | Applying single-expiry $h_{\text{cal}} \le \min T_i$ everywhere breaks portfolios with short-dated hedges expiring inside horizon $h_{\text{cal}}$. | Generalized Phase 8 `_build_mc_event_schedule` to multi-asset portfolio Monte Carlo (evolving spot + FX through each maturity $t_k$, settling local expiry payoff and compounding cash to $h_{\text{cal}}$), while keeping Historical Simulation strictly bounded at $h_{\text{cal}} \le \min T_i$. |
| **A1-M01** | **Medium** | Risk Attribution Identities | Claiming finite-difference empirical Component VaR sums identically to discrete VaR fails on finite samples with jump/step quantiles. | Elevated **exact discrete Acerbi–Tasche Component ES** ($\sum_i \text{CES}_i = \text{ES}_\alpha$ identically) + **exact leave-one-out Incremental VaR/ES**; marked empirical Component VaR residual explicitly (`NON_EXACT_EMPIRICAL_VAR_ALLOCATION`). |
| **A1-M02** | **Medium** | Position Lifecycle | Retaining partially unwound or expired `OptionPosition` records active inflates risk; mutating `Strategy` breaks immutability. | Added `PortfolioPositionStatus` filtering strictly `OPEN` holdings into live MTM/VaR, tracking `inactive_position_count`, and requiring immutable revisions for partial closes. |
| **A1-M03** | **Medium** | Numerical Stability & Conditioning | Rank-deficient collinear baskets (`EURUSD`/`USDINR`/`EURINR`) crash standard Cholesky with `DivisionByZero` or tiny negative pivots. | Specified **Complete-Pivoted Cholesky** (`B = K x r` rectangular factor) + optional Symmetric Jacobi spectral audit (`K <= 60`), rejecting genuinely negative eigenvalues below $-\tau_{\text{indef}}$ while handling PSD singular zero pivots cleanly. |
| **A1-L01** | **Low** | Resource & Pure-Decimal Runtime | Uncapped `20,000` MC paths across `100` options exceeds practical pure-`Decimal` runtimes (`10M+` BSM evaluations). | Enforced `MAX_PORTFOLIO_ASSETS = 50`, `MAX_RISK_FACTORS = 100`, `MAX_PORTFOLIO_MC_PATHS = 10_000`, `MAX_PORTFOLIO_MC_OP_BUDGET = 2_000_000`, and `MAX_PORTFOLIO_MC_REVAL_OPS = 200_000` with explicit ADR-003 escalation notes. |

### Independent Audit #2
Re-verified every remediation in Audit #1 against Phase 8 code and financial invariants:
- Verified `A1-C01` algebraic P&L decomposition $\sum_c [FX_0 \Delta V_c + \Delta FX \cdot V_{c,0} + \Delta FX \cdot \Delta V_c] = V_{\text{base},s} - V_{\text{base},0}$ is exact with zero rounding gap.
- Identified and resolved two new Low refinements during Audit #2:
  - **A2-L01 (Low — Settled Cash vs. Initial Option Cash Flow Double-Count):** Explicitly prohibited adding `Strategy.net_initial_cash_flow` / `entry_premium` into `Portfolio.cash_balances` during forward MTM VaR (`include_cash_in_fx_risk` applies strictly to explicit `PortfolioCashBalance` entries, keeping option MTM loss invariant to historical entry price as in Phase 8).
  - **A2-L02 (Low — Jacobi Runtime vs. Complete-Pivoted Cholesky Tiering):** Bounded pure-`Decimal` Jacobi spectral diagnostics at `MAX_SPECTRAL_DIAG_FACTORS = 60` while scaling Complete-Pivoted Cholesky cleanly up to `MAX_RISK_FACTORS = 100` (`<= 333K` ops).
- **Audit #2 Verdict:** **Zero remaining Critical, High, Medium, or Low findings.** All architectural boundaries, Phase 1–8 compatibilities, mathematical identities, and resource caps are verified sound for Phase 9.2 authorization.

---

## 11. Explicit Known Limitations
1. **No Quanto / Composite Options:** Option strikes and settlements must match their underlying asset currency (`asset.currency == contract.currency`).
2. **European Analytical BSM + Phase 2 Expiry Scope:** American/Bermudan early-exercise options remain excluded until an explicit American pricing engine (binomial/PDE/LSM) is authorized; Phase 8/9 non-dividend BSM ignores discrete cash dividends unless future extensions incorporate dividend yield/schedules.
3. **Pure-`Decimal` Throughput Ceiling:** Multi-asset Monte Carlo compute caps (`MAX_PORTFOLIO_MC_REVAL_OPS = 200_000`) intentionally bound pure-`Decimal` runtime; institutional large-book simulation (`100,000+` paths across `500+` contracts) would require an explicit opt-in vectorized boundary adapter beyond Phase 9.
4. **No Persistence / UI / Live OMS Implemented Yet:** Database storage protocols and stress reporting contracts are architectural boundaries only; SQLAlchemy/PostgreSQL persistence, dashboards, and live trading remain outside Phase 9 scope. OptionsLab remains non-ready for unattended real-money capital allocation until those controls and empirical backtesting are completed.

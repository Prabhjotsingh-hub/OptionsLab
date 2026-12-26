# OptionsLab Phase 12 — Portfolio-Level Risk Overlay (`strategy/portfolio_overlay.py`)

**Entry Points:**
- `strategy.portfolio_overlay.assess_portfolio_compatibility(candidate, evaluation, portfolio=None, portfolio_market_snapshot=None, overlay_config=None, *, aligned_returns=None, covariance_spec=None, historical_var_config=None, parametric_var_config=None, monte_carlo_config=None, stress_scenarios=None, margin_schedule=None, contract_tenor_buckets=None, market_context=None, candidate_asset=None, operating_mode=None) -> PortfolioImpactAssessment`
- `strategy.portfolio_overlay.assess_portfolio_compatibility_batch(candidates, evaluations, portfolio=None, portfolio_market_snapshot=None, overlay_config=None, *, ...) -> PortfolioImpactBatchResult`

**Purpose:** Evaluate whether a validated Stage 12.3 `StrategyCandidateSpec` + Stage 12.4 `StrategyEvaluationMetrics` pair is compatible with an existing multi-asset, multi-currency `Portfolio` across capital/cash adequacy, recomputed portfolio margin, CSP cash collateral, Greeks, notional/HHI/FX/expiry/sector concentration, tail risk (Historical/Parametric/Monte Carlo VaR & ES), and deterministic stress scenarios — producing purely analytical, non-executable compatibility assessments.

---

## 1. Non-Negotiable Architecture, Scope & Decimal Invariants

1. **No Portfolio, No Silent Fabrication:**
   - When `portfolio is None`, returns `PortfolioImpactAssessment` with `portfolio_assessed=False`, `compatibility_status=NOT_ASSESSED_NO_PORTFOLIO`, `overall_limit_status=NOT_APPLICABLE`, `is_blocking=False`, and explicit `assumptions_notes`.
   - When `portfolio is not None`, `portfolio_market_snapshot` (`PortfolioMarketSnapshot`) is mandatory and strictly checked for timestamp monotonicity (`valuation_timestamp >= portfolio.as_of`, `>= evaluation.as_of_utc`, `>= candidate.strategy.created_at`) and stale-input alignment.
2. **Baseline-Scoped Spot Inputs & Strict Pro-Forma Registration:**
   - If the candidate targets an underlying asset not yet present on `portfolio.assets`, `_resolve_candidate_asset` resolves its `UnderlyingAsset` explicitly via `candidate_asset` or `market_context.underlying_asset` (raising `StrategyPortfolioError` if missing in strict single-candidate evaluation).
   - `_baseline_market_snapshot` filters `asset_inputs` and `settlement_spot_prices` strictly to `{asset.asset_id for asset in portfolio.assets}` when evaluating baseline `portfolio` (`value_portfolio`, VaR/ES, and stress), while evaluating `pro_forma` against the full `portfolio_market_snapshot`.
   - Active-position filtering in exposure and margin aggregation uses only `portfolio.active_standalone_positions` and open legs (`mp.is_open`) of `portfolio.active_strategies`, ignoring closed/expired history.
3. **Isolated Decimal Context & Pure Stdlib Execution:**
   - Public entry points wrap execution inside isolated `Decimal` contexts (`prec=28`, `ROUND_HALF_EVEN`, clearing ambient `Inexact`/`Rounded` traps) and `strategy/models.py` validators run under `_isolated_stage125_decimal_context()` with scale-aware reconciliation tolerances (`max(1e-18, 1e-24 * scale)`).
   - Zero `numpy`, `scipy`, `pandas`, `sklearn`, network HTTP clients, or wall-clock calls appear anywhere in `strategy/`. All provenance tags remain research-only (`research_only=True`, `live_trading_authorized=False`).

---

## 2. Capital, Recomputed Margin, CSP Collateral & Spread-Group Semantics

1. **CF0 & Free-Cash Separation (No Double-Counting):**
   - Baseline cash balances derive from `base_val.valuation.currency_exposures`. Pro-forma cash adds `candidate.net_initial_cash_flow` (`CF0`, already net of entry premium cash flow and entry transaction costs) in candidate currency; option MTM enters equity via `valuation`, never double-counted into cash.
   - Free cash equals `cash_balance - locked_cash`, where `locked_cash` sums `existing_reserved_cash_by_currency` plus recomputed portfolio initial margin plus new CSP gross cash collateral.
2. **Cash-Secured Put (CSP) Collateral & Upfront Short-Lot Stripping:**
   - `_detect_existing_csp_short_quantities` identifies baseline CSP short lots from active strategies tagged `metadata["family"] == "CASH_SECURED_PUT"` or `overlay_config.existing_csp_contract_ids`. When `existing_reserved_cash_by_currency[ccy] > 0`, `_strip_cash_backed_short_qty` removes those backed CSP short quantities from `base_snaps` and `pro_snaps` *before* invoking `backtesting.accounting.margin.compute_margin_requirement`.
   - For a `CASH_SECURED_PUT` candidate, new uncovered short contracts equal `new_uncov_qty = max(0, pro_short_uncov - base_short_uncov)`, locking `csp_gross = strike * new_uncov_qty * multiplier` (`100%` cash collateral) and stripping `new_uncov_qty` from `pro_snaps` unconditionally so short-put margin is never stacked onto CSP collateral — while preserving any pre-existing naked short-put margin and allowing closing `LONG_PUT` netting (`new_uncov_qty == 0`).
3. **Portfolio Margin Recomposition & Spread-Cap Isolation:**
   - Margin schedules resolve in precedence: `overlay_config.margin_schedules_by_currency[ccy]` -> `margin_schedule` argument -> explicit `VersionedMarginScheduleRegistry` lookup (error on ambiguous multi-match; explicit `STANDALONE_ADDITIVE_PROXY` fallback when absent).
   - If baseline and candidate share a contract inside `existing_spread_groups` or candidate spread groups overlap a baseline short or spread leg (`isolate_cand_margin`), candidate margin is isolated (`pro_margin = base_margin + c_snap.initial_margin`) with warning `SHARED_CONTRACT_SPREAD_CAP_ISOLATED`, preventing duplicate `spread_groups` errors and preventing baseline spread caps from absorbing newly added ungrouped short legs.
   - Foreign-currency active holdings apply both `existing_reserved_cash_by_currency` CSP stripping and `existing_spread_groups` filtered to that currency's active instruments (`PORTFOLIO_RECOMPUTED_PARTIAL_FOREIGN` flagged if any foreign currency lacks an active margin schedule).
   - Multi-currency cash sufficiency honors `allow_cross_currency_cash_pooling` (enforcing `pro_forma_free_cash_cand_ccy >= 0` when `False`).

---

## 3. Concentration, Greeks, Tail Risk, Stress & Breach Transitions

1. **Exposure & Concentration Metrics (`PortfolioExposureSummary`):**
   - Computes equity, option MV, cash, gross notional, base-currency dollar delta, Vega, Theta, Rho, HHI concentration (`sum(w_i^2)`), single-underlying share, FX shares, expiry-bucket shares, and asset-level `sector_notional_shares` (explicitly `None` with unavailable tracking whenever any active asset lacks sector metadata in `overlay_config.asset_sectors`).
2. **Phase 9 Tail Risk & Stress Integration:**
   - Evaluates configured Phase 9 engines (`calculate_portfolio_historical_var_es`, `calculate_portfolio_parametric_delta_normal_var_es`, `calculate_portfolio_monte_carlo_var_es`, `evaluate_portfolio_stress_batch`) using `PortfolioComponentKind.ASSET` contributions for `candidate_asset_es_share`.
   - When `preferred_risk_methodology` is uncomputed, emits an explicit warning and selects fallback according to `use_conservative_max_tail_risk`.
   - For strict baseline stress (`allow_unused_factors=False`), if `portfolio` lacks candidate-only contracts/assets, retries baseline with `allow_unused_factors=True` and candidate-only contract shocks stripped (preserving strictness on `pro_forma`).
   - Non-positive portfolio equity avoids arbitrary sentinel ratios (`baseline_value`/`pro_forma_value` reported as `None` with `pro_forma_breached=True` in `_evaluate_equity_ratio_limit`).
3. **Breach Transitions, `N=1` Exemption & Blocking Precedence:**
   - Every limit record assigns one of `WITHIN_LIMIT`, `NEW_BREACH`, `RESOLVED_EXISTING_BREACH`, `REDUCES_EXISTING_BREACH` (non-blocking), `WORSENS_EXISTING_BREACH`, `UNCHANGED_EXISTING_BREACH` (controlled by `block_on_unchanged_existing_breach`), or `NOT_APPLICABLE`.
   - `REDUCES_EXISTING_BREACH` on equity-ratio checks requires `pro_forma_equity_base >= baseline_equity_base`.
   - When `exempt_single_asset_hhi_when_hedging=True` and `active_asset_count == 1`, single-asset concentration breaches become non-blocking `WARNING` checks only when the candidate strictly reduces portfolio risk (lower primary ES when available, or strictly lower `|dollar_delta_base|`) *and* worsens neither worst stress loss (`<= 0`) nor Vega (`|pro_vega| <= |base_vega|` when tail/stress metrics are unavailable).
   - Blocking precedence: `BLOCKED_CASH_SHORTFALL` > `BLOCKED_VAR_ES_LIMIT` > `BLOCKED_STRESS_LOSS` > `BLOCKED_GREEK_LIMIT` > `BLOCKED_CONCENTRATION_LIMIT` > `CONCENTRATION_WARNING` > `DIVERSIFYING_ACCEPTABLE` vs `NEUTRAL_WITHIN_LIMITS`.

---

## 4. Documented Limitations & Fail-Fast Batch Behavior

- Margin recomputation uses Phase 10 `MarginScheduleConfig` (standard research percentage + spread-cap approximation, not full exchange CME/SPAN intra-expiry calendar margin algorithms).
- Single-candidate errors (timestamp causality, unregistered asset without `candidate_asset`, missing FX rate, Phase 9/10 valuation errors) raise typed `StrategyPortfolioError` / `StrategyContextError` / `StrategyValidationError`; `assess_portfolio_compatibility_batch` sorts inputs canonically by `candidate_id` for order-invariant `batch_id` / `batch_checksum_sha256` and preserves fail-fast exception propagation.
- `strategy/__init__.py` keeps `__all__ == ()` until Stage 12.8 root export consolidation.

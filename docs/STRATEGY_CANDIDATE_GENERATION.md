# OptionsLab Phase 12 — Deterministic Strategy Candidate Generator (`strategy/generator.py`)

**Entry Point:** `strategy.generator.generate_strategy_candidates(...) -> CandidateGenerationResult`  
**Purpose:** Transform a validated Stage 12.2 `(MarketContextSnapshot, ChainQuoteUniverse)` pair into executable-priced, margin- and collateral-checked, deterministically ordered `StrategyCandidateSpec` objects and machine-readable `StrategyRejectionRecord` audits.

---

## 1. Function Signature & Decimal Isolation

```python
generate_strategy_candidates(
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    *,
    generation_config: StrategyGenerationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    margin_registry: VersionedMarginScheduleRegistry,
) -> CandidateGenerationResult
```

All internal financial calculations execute inside an isolated `localcontext(DefaultContext)` configured with `CALCULATION_DECIMAL_PRECISION` (28 digits) and `ROUND_HALF_EVEN`, shielding generation from caller thread-local precision changes or `Inexact`/`Rounded` Decimal traps.

---

## 2. Entry Context, Provenance & Quote Qualification Gates

1. **Runtime & Snapshot Consistency:** Enforces exact types, `MAX_CHAIN_QUOTES_PER_UNIVERSE` bound, matching `underlying_asset` and `risk_free_rate`, non-future chain/quote timestamps (`<= context.as_of_utc`), and exact `universe_checksum_sha256 == context.option_chain_digest_sha256`.
2. **Operating Mode & Synthetic Blocking:**
   - `LIVE_ANALYTICAL`: raises `StrategyDataProvenanceError` if synthetic context or quotes are supplied, and unconditionally rejects non-`DataOrigin.OBSERVED` quotes (`ZERO_LIQUIDITY_OR_EOD_ONLY`).
   - `HISTORICAL_BACKTEST`: blocks synthetic context/quotes (`SYNTHETIC_DATA_BLOCKED`) unless `allow_synthetic_in_backtest=True`.
   - Ineligible context raises `StrategyEligibilityError` if `fail_on_ineligible_context=True`, or returns zero candidates with `INVALID_MARKET_CONTEXT`.
3. **Quote-Level Qualification (`_qualify_entry`):**
   - Rejects non-`EUROPEAN` exercise style (`UNSUPPORTED_STRATEGY_FAMILY`), missing `settlement_type` (`MISSING_SETTLEMENT_TYPE`), non-`ACTIVE` `CanonicalInstrumentRecord.status` when configured (`STALE_MARKET_DATA`), and non-`REGULAR` quote `session_status` when configured (`STALE_MARKET_DATA`).
   - Ranks `HistoricalDataGrade` across all 4 grades (`REJECTED < BRONZE < SILVER < GOLD`) against `max(min_quote_grade, min_execution_grade)`.
   - Rejects crossed/zero-bid or missing two-sided quotes (`MISSING_OR_ONE_SIDED_QUOTE`), relative spreads above `max_relative_bid_ask_spread` (`SPREAD_EXCEEDS_THRESHOLD`), physical settlement inside `physical_expiry_week_min_dte` unless overridden (`PHYSICAL_EXPIRY_WEEK_BLOCKED`), missing `tick_size` (`MISSING_CONTRACT_SPECIFICATION`), or missing segment/fee/margin schedule (`MISSING_FEE_OR_MARGIN_SCHEDULE`). Zero silent fallbacks are used.

---

## 3. Strike Selection, Expiry Selection & Structural Ordering

- **Strike Selection (`StrikeSelectionMode`):** `EXACT_STRIKE`, `RELATIVE_TO_SPOT_PCT`, `MONEYNESS_BAND`, and `NEAREST_ELIGIBLE` strictly respect distance/band constraints and reject absent or duplicate `(expiration_date, option_type, strike_price)` entries (`DUPLICATE_CANDIDATE` / `INVALID_STRIKE_STRUCTURE`) without nearest-neighbor silent substitution.
- **Expiry Selection (`ExpirySelectionMode`):**
  - `NEAREST_EXPIRY`, `DTE_RANGE`, `EXACT_EXPIRY` (honoring explicitly named future expirations beyond `max_dte_days`), `HORIZON_BOUNDED` (setting `evaluation_horizon_days = max_horizon_days` and enforcing $\le \text{DTE}_{\min}$), and `CALENDAR_PAIR` with `min_calendar_leg_gap_days`.
- **Canonical Leg Orderings:**
  - Verticals: $K_{\text{low}} < K_{\text{high}}$; `BULL_CALL_SPREAD` & `BEAR_PUT_SPREAD` also reject non-debit net cash flows (`>= 0`); `BULL_PUT_SPREAD`, `BEAR_CALL_SPREAD`, `IRON_CONDOR`, and `IRON_BUTTERFLY` reject non-positive `net_premium_cash_flow` (`<= 0`).
  - `IRON_CONDOR`: strictly ordered $K_1 < K_2 < K_3 < K_4$ (`long_put < short_put < short_call < long_call`).
  - `IRON_BUTTERFLY`: shared short body $K_1 < K_{\text{body}} = K_{\text{put,short}} = K_{\text{call,short}} < K_3$.
  - `CALENDAR_SPREAD`: $T_{\text{front}} < T_{\text{back}}$ with $K_{\text{front}} = K_{\text{back}}$.
  - `DIAGONAL_SPREAD`: $T_{\text{front}} < T_{\text{back}}$ with $K_{\text{front}} \ne K_{\text{back}}$.

---

## 4. Executable Pricing, Freeze-Slice Brokerage, Margin & CSP Collateral

1. **Liquidity & Execution Pricing:** Each leg runs Phase 10 `evaluate_quote_liquidity` and `price_order_against_quote` (`OrderSide.BUY` for `LONG`, `SELL` for `SHORT`), setting `executable_entry_price = rounded_fill_price` and accumulating explicit slippage.
2. **Freeze-Quantity Slicing:** Under `FreezeQuantityPolicy.REJECT_ABOVE_FREEZE`, leg quantities exceeding `CanonicalInstrumentRecord.freeze_quantity` are rejected (`RESOURCE_LIMIT_REACHED`). Under `SLICE_INTO_CHILD_ORDERS`, `_calculate_leg_transaction_costs` decomposes `leg_qty` into child slices (capped at `_MAX_CHILD_SLICES_PER_LEG = 50`) so `FLAT_PER_ORDER` brokerage and statutory rounding scale accurately per slice.
3. **Defined-Risk Spread Groups & Paise Allocation:** `_build_candidate_spread_groups` places `LONG` leg IDs before `SHORT` leg IDs and quantizes non-zero caps upward to `0.01` (`ROUND_CEILING`):
   - Debit verticals (`BULL_CALL_SPREAD`, `BEAR_PUT_SPREAD`): cap = `0`.
   - Credit verticals (`BULL_PUT_SPREAD`, `BEAR_CALL_SPREAD`): cap = $\max(0, (K_{\text{high}} - K_{\text{low}}) \cdot q \cdot m - \text{net\_cf})$.
   - `IRON_CONDOR` & `IRON_BUTTERFLY`: ONE 4-leg group with cap = $\max(0, \max(W_{\text{put}}, W_{\text{call}}) \cdot q \cdot m - \text{net\_cf})$.
4. **Capital Required & Cash-Secured Put Decomposition (`CashSecuredPutCollateralSpec`):**
   - `CASH_SECURED_PUT` never uses naked option margin as full backing:
     $$\text{capital\_required} = \max\big(K \cdot q \cdot m - \text{net\_cf},\; \text{initial\_margin} + \text{open\_fees}\big)$$
     evaluated against `available_capital_budget - existing_reserved_cash` and `max_risk_per_trade`.
   - Defined-risk credit verticals, Iron Condors, and Iron Butterflies use $\max(\text{initial\_margin}, \text{spread\_cap})$ (since `compute_margin_requirement` already caps initial margin consistently).
   - Long-only / straddles / strangles / calendars / diagonals use $\max(\text{initial\_margin} + \text{open\_fees},\; \max(0, -\text{net\_cf}) + \text{initial\_margin})$.
5. **Deterministic Outputs & Resource Controls:** `max_candidates_per_family` halts only that family and records `RESOURCE_LIMIT_REACHED`, whereas `max_combinations_examined` and `max_generated_candidates` halt global generation cleanly (or raise `StrategyResourceLimitError` when `fail_on_resource_limit=True`). Final candidates are sorted deterministically by `(family, unique_strikes, leg_contract_ids, candidate_id)` and hashed into `result_checksum_sha256` with `research_only=True` and `live_trading_authorized=False`.

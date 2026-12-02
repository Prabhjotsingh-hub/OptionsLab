# OptionsLab — Multi-Leg Strategy Payoff Calculation Service Design

This document specifies the architecture, mathematical algorithms, numerical provenance rules, and public contracts of the Phase 3 Multi-Leg Strategy Payoff Calculation Service (`core/strategy_payoff.py`).

---

## 1. Compatibility Gate (`validate_strategy_for_expiry_payoff`)

While the `Strategy` domain model supports general multi-leg option structures (including different expiration dates for future calendar/diagonal valuation), terminal payoff aggregation at expiration is mathematically defined only for a single shared expiration date $T$ and European exercise semantics.

Every public function in `core/strategy_payoff.py` invokes `validate_strategy_for_expiry_payoff(strategy)` before performing any computation:
1. Non-`Strategy` input $\implies$ `DomainValidationError`
2. Empty `legs` $\implies$ `StrategyConsistencyError`
3. Mismatched `underlying_asset_id` across legs $\implies$ `StrategyConsistencyError`
4. Mismatched `currency` across legs $\implies$ `CurrencyMismatchError`
5. Mismatched `expiration_date` across legs $\implies$ `StrategyConsistencyError`
6. Non-European `exercise_style` (`AMERICAN` or `BERMUDAN`) $\implies$ `UnsupportedContractError` (delegated to Phase 2's `validate_european_contract`)

---

## 2. Dual Numerical Provenance Architecture

### A. Public Decimal Spot Evaluation (Phase 2 Reuse)
- `calculate_strategy_expiry_payoff(strategy, expiry_price)` delegates each leg's terminal payoff directly to Phase 2's `calculate_contract_expiry_payoff` and sums in deterministic leg order (`0..n-1`) inside `calculation_decimal_context()` (`28` significant digits, `ROUND_HALF_EVEN`).
- `calculate_strategy_payoff_at_price(strategy, expiry_price, *, include_leg_payoffs=True)` computes each leg's public net P&L via `leg_expiry_payoff + leg.net_initial_cash_flow` and aggregates `expiry_payoff` and `net_pnl` in deterministic `0..n-1` order inside `calculation_decimal_context()`.

### B. Authoritative Exact-Rational Analysis (`fractions.Fraction`)
- Analytical break-even detection, asymptotic tail slopes, maximum profit/loss extrema, and report summary cash flows convert each leg's original validated `Decimal` fields individually to `Fraction` prior to arithmetic (never reading already-rounded Phase 1 `Decimal` properties):
  $$\text{CF}_{\text{prem}, i}^{\mathbb{Q}} = -d_i \cdot \text{Fraction}(p_i) \cdot \text{Fraction}(q_i) \cdot \text{Fraction}(m_i), \qquad \text{CF}_{0, i}^{\mathbb{Q}} = \text{CF}_{\text{prem}, i}^{\mathbb{Q}} - \text{Fraction}(c_i)$$
- Public `Decimal` fields on `StrategyBreakEvenSegment`, `PayoffBound`, and `StrategyPayoffReport` are converted independently from their exact rational values using single-step `Decimal(numerator) / Decimal(denominator)` inside `calculation_decimal_context()`.

---

## 3. Piecewise-Linear Break-Even & Extremum Algorithms

Let $0 = K_0^{\mathbb{Q}} < K_1^{\mathbb{Q}} < \dots < K_m^{\mathbb{Q}}$ be the sorted unique rational strike prices of the strategy's legs, and let $Y_j^{\mathbb{Q}} = \Pi_{\mathbb{Q}}(K_j^{\mathbb{Q}})$.

1. **Bounded Regimes $[K_{j-1}^{\mathbb{Q}}, K_j^{\mathbb{Q}}]$ ($1 \le j \le m$)**:
   - $Y_{j-1}^{\mathbb{Q}} == 0$ and $Y_j^{\mathbb{Q}} == 0$ $\implies$ closed zero-P&L interval $[K_{j-1}^{\mathbb{Q}}, K_j^{\mathbb{Q}}]$.
   - Single zero endpoint $\implies$ boundary point root.
   - Strict sign change ($Y_{j-1}^{\mathbb{Q}} \cdot Y_j^{\mathbb{Q}} < 0$) $\implies$ unique interior point root $S_{\text{exact}}^* = K_{j-1}^{\mathbb{Q}} - Y_{j-1}^{\mathbb{Q}} / A_j^{\mathbb{Q}}$.
2. **Unbounded Right Tail $[K_m^{\mathbb{Q}}, \infty)$** with slope $A_\infty^{\mathbb{Q}} = \sum_{i \in \text{CALL}} d_i U_i^{\mathbb{Q}}$:
   - $Y_m^{\mathbb{Q}} == 0$ and $A_\infty^{\mathbb{Q}} == 0$ $\implies$ upper-unbounded zero-P&L interval $[K_m^{\mathbb{Q}}, \infty)$ (`upper_bound=None, upper_unbounded=True`).
   - $Y_m^{\mathbb{Q}} == 0$ and $A_\infty^{\mathbb{Q}} \ne 0$ $\implies$ boundary point root $\{K_m^{\mathbb{Q}}\}$.
   - Opposite signs between $Y_m^{\mathbb{Q}}$ and $A_\infty^{\mathbb{Q}}$ $\implies$ unique interior tail root $S_{\text{exact}}^* = K_m^{\mathbb{Q}} - Y_m^{\mathbb{Q}} / A_\infty^{\mathbb{Q}} > K_m^{\mathbb{Q}}$.
3. **Connected-Component Coalescing**:
   - Adjacent raw components sharing an endpoint (`prev.upper == curr.lower`) are merged into a single connected component before `Decimal` conversion, preventing duplicate boundary roots or split intervals (e.g., merging $[0, 90]$ and $\{90\}$ into `INTERVAL [0.00, 90.00]`).
## 4. Phase 3 Step 3 — Strategy Price Grid & Payoff Series Engine (`core/price_grid.py`)

### A. Deterministic Grid-Generation Contract & Resource Limits
- **Base Grid Size Limits**: `MIN_GRID_POINTS = 1`, `MAX_BASE_GRID_POINTS = 10_000`.
- **Merged / Total Grid Limit**: `MAX_TOTAL_GRID_POINTS = 10_500`. Merged grids exceeding this limit after inserting critical coordinates raise `DomainValidationError` rather than truncating or silently omitting critical points.
- **Equal Bounds & Single-Point Grids (`generate_uniform_price_grid`)**:
  - `min_price == max_price` is valid **if and only if** `steps == 1`, returning `(min_price,)`.
  - `steps == 1` with `min_price < max_price`, or `steps >= 2` with `min_price == max_price`, is rejected with `DomainValidationError`.
  - For `steps >= 2` and `min_price < max_price`, endpoints `[min_price, max_price]` are inclusive and interior points are computed inside `calculation_decimal_context()` (`28` significant digits, `ROUND_HALF_EVEN`); if bounds are so narrow relative to `steps` that 28-digit Decimal values collapse, `PayoffCalculationError` is raised.

### B. Automatic Bounds Methodology (`compute_automatic_price_bounds` & `build_strategy_price_grid`)
1. Validates strategy eligibility via `validate_strategy_for_expiry_payoff(strategy)` before computing bounds.
2. Reference coordinate set $\mathcal{R}$ combines all `strategy.unique_strikes` ($> 0$) and all finite break-even coordinates from Step 2 (`POINT` roots, bounded `INTERVAL` endpoints, and the finite `lower` bound of any upper-unbounded `INTERVAL`, never inventing a finite coordinate for `+\infty`; strategies with `NONE` break-even use strikes only).
3. Computes $P_{\min} = \min(\mathcal{R})$, $P_{\max} = \max(\mathcal{R}) > 0$, and deterministic margin:
   $$M = \max\bigl((P_{\max} - P_{\min}) \times 0.25,\; P_{\max} \times 0.20\bigr) > 0$$
4. Sets `min_price = max(Decimal("0.00"), P_min - M)` (clamping to `0.00` when negative prices would otherwise result) and `max_price = P_max + M`.
5. `steps == 1` is disallowed in `AUTO` or one-sided modes (requiring explicit equal `min_price` and `max_price` with `steps=1`).

### C. Explicit Sequence Contract (`validate_explicit_price_sequence`)
- Caller-supplied sequences must already be **strictly ascending** ($p_k > p_{k-1}$) with **no duplicates** (`p_k == p_{k-1}`), length $1 \le N \le 10\_500$, and finite non-negative Decimal-coercible values (`bool`, `float`, `NaN`, `Infinity`, and negative values are rejected). Exact input `Decimal` values are preserved without silent sorting or deduplication.

### D. Critical Coordinate Inclusion, Collision Protection & `is_exact` Preservation
- Break-even coordinates for the grid are obtained through Step 2's shared public-Decimal resolver (`calculate_exact_strategy_break_even_coordinates`), guaranteeing identical precision-collapse checks: distinct exact break-even segments or bounded interval endpoints that collapse to the same 28-digit `Decimal` coordinate raise `PayoffCalculationError`.
- Requested in-range coordinates (`include_strikes`, `include_break_evens`, `include_zero`) are merged into the base grid and deduplicated cleanly by exact `Fraction` identity; if two distinct exact rational critical coordinates (e.g., a strike and a slightly offset break-even root) map to the same 28-digit `Decimal`, `PayoffCalculationError` is raised rather than silently merging them. Genuinely equal exact rational coordinates (such as a strike that is also a break-even endpoint) merge cleanly into a single `CriticalPricePoint`.
- Finite break-even coordinates retain `is_exact = (Fraction(public_decimal) == exact_fraction)` so rounded rational roots (such as `310/3`) or $>28$-digit interval endpoints are never misrepresented as exact.

### E. Payoff Series & Atomic Failure Behavior (`calculate_strategy_payoff_series` & `calculate_strategy_payoff_range`)
- Validates strategy compatibility (`validate_strategy_for_expiry_payoff`) and all prices/flags **before** evaluating any leg payoffs, failing atomically with zero partial output.
- Evaluates each price via Step 2's `calculate_strategy_payoff_at_price`, preserving exact requested prices and deterministic leg ordering (`0..n-1`) without duplicating payoff formulas.

---

## 5. Extrema Over $[0, \infty)$ (Step 2 Analytical Bounds)
- `max_profit`: `UNLIMITED` if $A_\infty^{\mathbb{Q}} > 0$, else `FINITE` at $\max_j Y_j^{\mathbb{Q}}$.
- `max_loss`: `UNLIMITED` if $A_\infty^{\mathbb{Q}} < 0$, else `FINITE` at $\min_j Y_j^{\mathbb{Q}}$.

# OptionsLab — Financial Assumptions & Quantitative Conventions

This document defines the canonical financial precision rules, unit semantics, cash-flow sign conventions, expiry payoff formulas, temporal conventions, and scope boundaries enforced by OptionsLab through Phase 2.

---

## 1. Monetary Precision & Numerical Computation Boundary

### A. Domain Monetary Values (`Decimal`)
- All monetary quantities, prices, strikes, premiums, transaction costs, contract quantities, multipliers, expiry payoffs, and net P&L outputs in `core/` are stored and computed as exact `decimal.Decimal` objects.
- **Binary Floating-Point Rejection**: Domain validators explicitly reject raw Python `float` inputs (e.g., `150.5`) and `bool` values on `Decimal` fields. Callers must pass `Decimal("150.50")`, `int`, or an exact numeric string `"150.50"`.
- **Negative-Zero Normalization**: Zero inputs and computed zero payoffs/P&Ls with a negative sign bit (e.g., `Decimal("-0.00")`) are normalized via `copy_abs()` to unsigned zero (`Decimal("0.00")`) while preserving decimal scale.
- **Non-Finite Rejection**: `NaN`, `+Infinity`, and `-Infinity` are rejected across all domain numeric fields.

### B. Internal Decimal Calculation Precision Policy (`CALCULATION_DECIMAL_PRECISION = 28`)
- All arithmetic and divisions inside the Core Options Payoff Engine (`core/payoff.py`) execute inside an isolated `decimal.localcontext()` configured with:
  - `prec = CALCULATION_DECIMAL_PRECISION` (`28` significant digits)
  - `rounding = decimal.ROUND_HALF_EVEN`
- **Context Isolation**: The engine never mutates the caller's global/thread-local `decimal.getcontext()`, and external changes to `decimal.getcontext().prec` (e.g., `prec = 6` or `prec = 50`) never alter payoff, break-even, or price-grid results.
- **Terminating vs. Non-Terminating Rational Break-Even Values**:
  - When the total unit denominator $U = q \times m$ divides the net initial cash flow $\text{CF}_0$ as a terminating base-10 decimal (e.g., $U = 100 = 2^2 \times 5^2$), the break-even price $S_T^*$ is exact and $\text{net\_pnl}(S_T^*) == \text{Decimal("0.00")}$ holds with zero residual.
  - When $U = q \times m$ has prime factors other than $2$ and $5$ that do not divide $\text{CF}_0$ (e.g., $q = 3, m = 100, c = 1.00 \implies \frac{1501}{300} = 5.00\overline{3}$), the infinite repeating decimal is not exactly representable as a finite base-10 `Decimal`. It is rounded to `CALCULATION_DECIMAL_PRECISION = 28` significant digits under `ROUND_HALF_EVEN`, and evaluating $\text{net\_pnl}(S_T^*)$ leaves a bounded 1-ULP residual satisfying:
    $$|\text{net\_pnl}(S_T^*)| \le (q \times m) \times 10^{-(\text{CALCULATION\_DECIMAL\_PRECISION} - 4)}$$

### C. Rounding Policy
- **Intermediate Calculations**: Never apply arbitrary currency rounding (e.g., 2 decimal places) to intermediate mathematical calculations or stored domain properties (`premium_per_contract`, `total_entry_premium`, `signed_premium_cash_flow`, `net_initial_cash_flow`, `gross_payoff`, `expiry_payoff`, `net_pnl`, `break_even_price`, `mid_price`, `spread`).
- **Presentation & Reporting**: Rounding for display (e.g., 2 decimal places for currency values, 4 decimal places for option Greeks) must occur strictly at the presentation or export boundary.

### D. Multi-Leg Strategy Exact-Rational vs. Public Decimal Contract (Phase 3)
- **Authoritative Exact-Rational Analysis (`fractions.Fraction`)**:
  - For multi-leg strategies, exact rational values derived from each `StrategyLeg`'s original validated `Decimal` inputs converted individually to `Fraction` (exact leg signed premium cash flow, exact leg transaction cost, exact leg net initial cash flow, and their exact strategy-level sums) are authoritative for analytical break-even solving, asymptotic upside slope, and `max_profit` / `max_loss` extrema.
  - Each public `Decimal` summary field on `StrategyPayoffReport` (`net_premium_cash_flow`, `total_transaction_cost`, `net_initial_cash_flow`, `asymptotic_upside_slope`, finite `max_profit.net_pnl`, finite `max_loss.net_pnl`, and break-even segment coordinates) is converted independently from its corresponding exact rational total using `calculation_decimal_context()` (`28` significant digits, `ROUND_HALF_EVEN`).
  - Because independently rounded `Decimal` totals are not closed under exact subtraction on extreme-precision inputs, `StrategyPayoffReport` does not enforce `net_initial_cash_flow == net_premium_cash_flow - total_transaction_cost`.
  - Phase 1's existing `Decimal` properties on `StrategyLeg` and `Strategy` are preserved unchanged; on extreme-precision inputs they may differ by rounding residuals from the exact rational totals.
- **Public Decimal Series & `StrategyPayoffPoint` Aggregation Contract**:
  - Public `Decimal` `series` points are constructed separately from exact rational analysis: each leg's public `expiry_payoff` and `net_pnl` follow the established Phase 2 `Decimal` calculation convention (`leg_expiry_payoff + leg.net_initial_cash_flow`), and `StrategyPayoffPoint.expiry_payoff` and `StrategyPayoffPoint.net_pnl` sum those displayed leg-level public values in deterministic leg order (`0..n-1`) inside `calculation_decimal_context()`.
  - Because of 28-digit `Decimal` rounding and operation-order differences, public `series` `net_pnl` values can differ slightly from exact break-even zeros, from independently rounded report cash flows, and from exact analytical `max_profit` / `max_loss` bounds. Exact extrema are never altered to accommodate rounded series values.

---

## 2. Explicit Financial Units & Cash-Flow Sign Conventions

| Concept | Domain Field / Property | Unit & Sign Definition | Constraint |
| :--- | :--- | :--- | :--- |
| **Underlying Expiry Price ($S_T$)** | `PayoffPoint.expiry_price` | Underlying asset spot price at expiration in `currency` per 1 unit | Finite `Decimal >= 0` |
| **Strike Price ($K$)** | `OptionContract.strike_price` | Exercise price in `currency` per 1 unit of the underlying asset | Finite `Decimal > 0` |
| **Contract Multiplier ($m$)** | `OptionContract.multiplier` | Number of underlying units covered by 1 option contract | Finite `Decimal > 0` (Explicit; no silent 100 default) |
| **Position / Leg Quantity ($q$)** | `OptionPosition.quantity`, `StrategyLeg.quantity` | Number of option contracts | Finite `Decimal > 0` (Direction is stored in `direction`) |
| **Direction Sign ($d$)** | `.direction_sign` | `+1` for `LONG` exposure, `-1` for `SHORT` exposure | `int` (`1` or `-1`) |
| **Entry Premium ($p$, Per Unit)** | `OptionPosition.entry_premium`, `StrategyLeg.entry_premium` | Unsigned gross option premium in `currency` per 1 underlying unit (pre-multiplier) | Finite `Decimal >= 0` |
| **Premium Per Contract** | `.premium_per_contract` | Unsigned gross premium for 1 contract: $p \times m$ | Exact `Decimal >= 0` |
| **Total Gross Entry Premium ($P_{\text{gross}}$)** | `.total_entry_premium` | Unsigned gross premium across all contracts: $p \times m \times q$ | Exact `Decimal >= 0` |
| **Signed Premium Cash Flow** | `.signed_premium_cash_flow` | Initial premium cash flow at entry: $-P_{\text{gross}}$ for `LONG` (debit paid); $+P_{\text{gross}}$ for `SHORT` (credit received) | Signed `Decimal` |
| **Transaction Cost ($c$)** | `OptionPosition.transaction_cost`, `StrategyLeg.transaction_cost` | Total execution cost (commissions + fees) for the position or leg in `currency`, **always treated as a cash outflow** | Finite `Decimal >= 0` (defaults to `Decimal("0.00")`) |
| **Net Initial Cash Flow ($\text{CF}_0$)** | `.net_initial_cash_flow` | `signed_premium_cash_flow - transaction_cost` (for `LONG`: $-P_{\text{gross}} - c$; for `SHORT`: $+P_{\text{gross}} - c$) | Signed `Decimal` |

---

## 3. Phase 2 Core Options Expiry Payoff & P&L Formulas

The Core Options Payoff Engine (`core/payoff.py`) evaluates **European-style** (`ExerciseStyle.EUROPEAN`) single-option positions at expiration ($t = T$). Non-European contracts (`AMERICAN`, `BERMUDAN`) are rejected explicitly with `UnsupportedContractError`.

### A. Per-Unit Intrinsic Value at Expiration
- **Call (`OptionType.CALL`)**:
  $$\text{intrinsic\_value\_per\_unit}(S_T) = \max(S_T - K, 0)$$
- **Put (`OptionType.PUT`)**:
  $$\text{intrinsic\_value\_per\_unit}(S_T) = \max(K - S_T, 0)$$

### B. Moneyness at Expiration (`Moneyness`)
- **Call**: `ITM` if $S_T > K$; `ATM` if $S_T = K$; `OTM` if $S_T < K$.
- **Put**: `ITM` if $S_T < K$; `ATM` if $S_T = K$; `OTM` if $S_T > K$.

### C. Gross Payoff, Signed Expiry Payoff, and Net P&L
Let $U = q \times m$ be the total number of underlying units controlled by the position:
1. **Unsigned Gross Payoff (Holder Payoff / Writer Obligation Magnitude)**:
   $$\text{gross\_payoff}(S_T) = \text{intrinsic\_value\_per\_unit}(S_T) \times q \times m \ge 0$$
2. **Signed Position Expiry Payoff**:
   $$\text{expiry\_payoff}(S_T) = d \times \text{gross\_payoff}(S_T) = \begin{cases} +\text{gross\_payoff}(S_T) & \text{if LONG } (d = +1) \\ -\text{gross\_payoff}(S_T) & \text{if SHORT } (d = -1) \end{cases}$$
3. **Net Profit / Loss (`net_pnl`)**:
   $$\text{net\_pnl}(S_T) = \text{expiry\_payoff}(S_T) + \text{CF}_0$$
   - **Long Position**: $\text{net\_pnl}(S_T) = +\text{gross\_payoff}(S_T) - P_{\text{gross}} - c$
   - **Short Position**: $\text{net\_pnl}(S_T) = -\text{gross\_payoff}(S_T) + P_{\text{gross}} - c$
   - **Long/Short Duality Identity**: For identical contract, quantity, and entry premium, at every $S_T \ge 0$:
     $$\text{net\_pnl}_{\text{LONG}}(S_T) + \text{net\_pnl}_{\text{SHORT}}(S_T) = -(c_{\text{LONG}} + c_{\text{SHORT}})$$

### D. Break-Even Underlying Price Set ($S_T \ge 0$)
Solving $\text{net\_pnl}(S_T) = 0$ subject to $S_T \ge 0$:

1. **Zero Initial Cash Flow ($\text{CF}_0 == 0 \implies \texttt{BreakEvenStatus.RANGE}$)**:
   - Occurs when $p = 0$ and $c = 0$, or on a short option where gross premium equals transaction cost ($P_{\text{gross}} = c > 0$).
   - **Call (`LONG` or `SHORT` with $\text{CF}_0 = 0$)**: $\text{net\_pnl}(S_T) = 0$ for all $S_T \in [0, K]$. Returns `BreakEvenStatus.RANGE` with `break_even_price = None`, `lower_bound = Decimal("0.00")`, `upper_bound = K`, `upper_unbounded = False`.
   - **Put (`LONG` or `SHORT` with $\text{CF}_0 = 0$)**: $\text{net\_pnl}(S_T) = 0$ for all $S_T \in [K, \infty)$. Returns `BreakEvenStatus.RANGE` with `break_even_price = None`, `lower_bound = K`, `upper_bound = None`, `upper_unbounded = True`.
2. **Non-Zero Initial Cash Flow ($\text{CF}_0 \ne 0$)**:
   - **Long Call ($\text{CF}_0 < 0$)**:
     $$S_T^* = K + \frac{-\text{CF}_0}{q \cdot m} = K + p + \frac{c}{q \cdot m} > K \quad (\texttt{BreakEvenStatus.UNIQUE})$$
   - **Short Call**:
     - If $\text{CF}_0 = P_{\text{gross}} - c > 0$:
       $$S_T^* = K + \frac{\text{CF}_0}{q \cdot m} = K + p - \frac{c}{q \cdot m} > K \quad (\texttt{BreakEvenStatus.UNIQUE})$$
     - If $\text{CF}_0 < 0$ ($c > P_{\text{gross}}$): Maximum possible P&L is negative ($\text{CF}_0 < 0$); returns `BreakEvenStatus.UNREACHABLE` (`break_even_price = None`).
   - **Long Put ($\text{CF}_0 < 0$)**:
     - Candidate root: $S_T^* = K - \left(p + \frac{c}{q \cdot m}\right) = K + \frac{\text{CF}_0}{q \cdot m}$.
     - If $S_T^* \ge 0$: returns `BreakEvenStatus.UNIQUE` (`break_even_price = S_T^*`).
     - If $S_T^* < 0$ (total entry cost per unit exceeds $K$): returns `BreakEvenStatus.UNREACHABLE` (`break_even_price = None`).
   - **Short Put**:
     - If $\text{CF}_0 < 0$ ($c > P_{\text{gross}}$): returns `BreakEvenStatus.UNREACHABLE` (`break_even_price = None`).
     - If $\frac{\text{CF}_0}{q \cdot m} > K$ (net credit per unit exceeds strike $K$, so position is profitable even at $S_T = 0$): returns `BreakEvenStatus.UNREACHABLE` (`break_even_price = None`).
     - Otherwise ($0 < \frac{\text{CF}_0}{q \cdot m} \le K$):
       $$S_T^* = K - \frac{\text{CF}_0}{q \cdot m} = K - \left(p - \frac{c}{q \cdot m}\right) \in [0, K) \quad (\texttt{BreakEvenStatus.UNIQUE})$$

### E. Signed Maximum Profit & Maximum Loss Semantics (`PayoffBound`)

`PayoffBound` represents a P&L extremum over $S_T \in [0, \infty)$ using two authoritative fields:
- `status: BoundStatus` (`FINITE` or `UNLIMITED`)
- `net_pnl: Decimal | None` (the exact signed net P&L extremum when `FINITE`, or `None` when `UNLIMITED`)

Specifically:
- `max_profit.net_pnl` is $\sup_{S_T \ge 0} \text{net\_pnl}(S_T)$. If a position loses money at every possible expiry price (e.g., a Short Call with $P_{\text{gross}} = 10.00$ and $c = 15.00$), `max_profit.net_pnl` is negative (`Decimal("-5.00")`), never clamped to `0.00`.
- `max_loss.net_pnl` is $\inf_{S_T \ge 0} \text{net\_pnl}(S_T)$. If a position profits at every possible expiry price (e.g., a Short Put with $K = 10.00, m = 100, q = 1, P_{\text{gross}} = 1100.00, c = 0.00$), `max_loss.net_pnl` is positive (`Decimal("100.00")`), never clamped to `0.00`.

| Position | Maximum Profit (`max_profit`) | Maximum Loss (`max_loss`) |
| :--- | :--- | :--- |
| **Long Call** | `BoundStatus.UNLIMITED` (`net_pnl=None`) | `BoundStatus.FINITE` at $S_T \le K$: `net_pnl` $= \text{CF}_0 = -(P_{\text{gross}} + c)$ |
| **Short Call** | `BoundStatus.FINITE` at $S_T \le K$: `net_pnl` $= \text{CF}_0 = P_{\text{gross}} - c$ | `BoundStatus.UNLIMITED` (`net_pnl=None`) |
| **Long Put** | `BoundStatus.FINITE` at $S_T = 0$: `net_pnl` $= K \cdot q \cdot m + \text{CF}_0$ | `BoundStatus.FINITE` at $S_T \ge K$: `net_pnl` $= \text{CF}_0 = -(P_{\text{gross}} + c)$ |
| **Short Put** | `BoundStatus.FINITE` at $S_T \ge K$: `net_pnl` $= \text{CF}_0 = P_{\text{gross}} - c$ | `BoundStatus.FINITE` at $S_T = 0$: `net_pnl` $= \text{CF}_0 - K \cdot q \cdot m$ |

---

## 4. Phase 3 Multi-Leg Strategy Expiry Payoff & Risk Analysis (`core/strategy_payoff.py`)

### A. Compatibility Restrictions
While the general `Strategy` domain entity permits multi-expiration or non-European legs for future valuation phases, every Phase 3 expiry payoff calculation calls `validate_strategy_for_expiry_payoff(strategy)` before any partial computation and rejects:
- Non-empty violations (`StrategyConsistencyError`)
- Different `underlying_asset_id` across legs (`StrategyConsistencyError`)
- Different `currency` across legs (`CurrencyMismatchError`)
- Different `expiration_date` across legs (`StrategyConsistencyError`)
- Non-European `exercise_style` (`AMERICAN` or `BERMUDAN` $\implies$ `UnsupportedContractError`)

### B. Exact Rational Cash-Flow & Piecewise-Linear Payoff Formulas
For each leg $i \in \{0, \dots, n - 1\}$ with direction sign $d_i \in \{+1, -1\}$ (`+1` for `LONG`, `-1` for `SHORT`), strike $K_i^{\mathbb{Q}} > 0$, deliverable units $U_i^{\mathbb{Q}} = q_i^{\mathbb{Q}} m_i^{\mathbb{Q}} > 0$, entry premium $p_i^{\mathbb{Q}} \ge 0$, and transaction cost $c_i^{\mathbb{Q}} \ge 0$ converted individually from validated `Decimal` inputs to `Fraction`:
1. **Exact Rational Cash Flows**:
   $$\text{CF}_{\text{prem}, i}^{\mathbb{Q}} = -d_i p_i^{\mathbb{Q}} U_i^{\mathbb{Q}}, \qquad \text{CF}_{0, i}^{\mathbb{Q}} = \text{CF}_{\text{prem}, i}^{\mathbb{Q}} - c_i^{\mathbb{Q}}, \qquad \text{CF}_0^{\mathbb{Q}} = \sum_{i=0}^{n-1} \text{CF}_{0, i}^{\mathbb{Q}}$$
2. **Exact Rational Strategy Net P&L on $S \in \mathbb{Q}_{\ge 0}$**:
   $$\Pi_{\mathbb{Q}}(S) = \text{CF}_0^{\mathbb{Q}} + \sum_{i=0}^{n-1} d_i U_i^{\mathbb{Q}} I_i^{\mathbb{Q}}(S)$$
3. **Strike-Induced Linear Regimes & Break-Even Coalescing**:
   - Sorted unique strikes $0 = K_0^{\mathbb{Q}} < K_1^{\mathbb{Q}} < \dots < K_m^{\mathbb{Q}}$ partition $[0, \infty)$ into bounded affine intervals $[K_{j-1}^{\mathbb{Q}}, K_j^{\mathbb{Q}}]$ and the unbounded right ray $[K_m^{\mathbb{Q}}, \infty)$ with asymptotic slope $A_\infty^{\mathbb{Q}} = \sum_{i \in \text{CALL}} d_i U_i^{\mathbb{Q}}$.
   - Zero-P&L intervals and interior/boundary point roots ($S_{\text{exact}}^* = K_{j-1}^{\mathbb{Q}} - Y_{j-1}^{\mathbb{Q}} / A_j^{\mathbb{Q}}$) are solved analytically in $\mathbb{Q}$ and coalesced across shared strike knots so adjacent zero intervals or shared boundary roots never produce duplicates or overlaps.
   - Each segment is converted to 28-significant-digit `Decimal` (`ROUND_HALF_EVEN`), with `is_exact = True` iff every finite public `Decimal` coordinate equals its exact rational counterpart.
4. **Signed Maximum Profit & Maximum Loss Classification**:
   - `max_profit`: `BoundStatus.UNLIMITED` (`net_pnl=None`) iff $A_\infty^{\mathbb{Q}} > 0$; otherwise `BoundStatus.FINITE` with signed `net_pnl` converted from $\max_{0 \le j \le m} \Pi_{\mathbb{Q}}(K_j^{\mathbb{Q}})$ (negative on always-losing strategies).
   - `max_loss`: `BoundStatus.UNLIMITED` (`net_pnl=None`) iff $A_\infty^{\mathbb{Q}} < 0$; otherwise `BoundStatus.FINITE` with signed `net_pnl` converted from $\min_{0 \le j \le m} \Pi_{\mathbb{Q}}(K_j^{\mathbb{Q}})$ (positive on always-profitable strategies).

### C. Deterministic Price Grids & Payoff Series (Phase 3 Step 3)
- **Resource Limits**: Generated base uniform grids support `1 <= steps <= 10_000`; merged grids (after inserting strikes, finite break-even coordinates, and zero bound) and explicit caller sequences support up to `MAX_TOTAL_GRID_POINTS = 10_500` points and raise `DomainValidationError` rather than dropping critical coordinates.
- **Degenerate Single-Point Grids**: `steps == 1` is accepted only when `min_price == max_price` (returning `(min_price,)`). Multi-point grids (`steps >= 2`) require `0 <= min_price < max_price`.
- **Automatic Bounds Margin**: `M = max((P_max - P_min) * 0.25, P_max * 0.20)` around reference extrema `[P_min, P_max]` formed from unique strikes and finite break-even coordinates (excluding $+\infty$ endpoints on upper-unbounded intervals), with lower bound clamped at `0.00`.
- **Explicit Sequences**: Preserves exact caller `Decimal` values under a strict-ascending, duplicate-free contract without silent sorting or filtering.
- **Exactness Provenance & Collision Protection**: Break-even coordinates merged into `PriceGrid` use Step 2's shared public-Decimal resolver and preserve `is_exact = (Fraction(public_decimal) == exact_rational)` via `CriticalPricePoint`. Any distinct exact rational break-even coordinates, bounded interval endpoints, or distinct critical coordinates that collapse into one 28-digit `Decimal` raise `PayoffCalculationError` rather than silently merging; genuinely equal exact rational coordinates merge cleanly.

---

## 5. Explicitly Deferred Functionality

The following capabilities remain deferred to subsequent authorized phases:
- Pre-expiry theoretical pricing (Black-Scholes-Merton, binomial trees, Monte Carlo).
- Analytical and numerical option Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$).
- Implied volatility solvers, historical volatility estimators, and volatility surface modeling.
- External market data ingestion, database persistence, portfolio VaR/Expected Shortfall, and Streamlit payoff charts.

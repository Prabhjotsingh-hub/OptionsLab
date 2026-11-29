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

## 4. Explicitly Deferred Functionality (Phases 3+)

The following capabilities remain deferred to subsequent authorized phases:
- Multi-leg strategy payoff aggregation and multi-root break-even detection.
- Pre-expiry theoretical pricing (Black-Scholes-Merton, binomial trees, Monte Carlo).
- Analytical and numerical option Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$).
- Implied volatility solvers, historical volatility estimators, and volatility surface modeling.
- External market data ingestion, database persistence, portfolio VaR/Expected Shortfall, and Streamlit payoff charts.

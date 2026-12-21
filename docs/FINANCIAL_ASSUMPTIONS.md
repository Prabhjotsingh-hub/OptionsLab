# OptionsLab — Financial Assumptions & Quantitative Conventions

This document defines the canonical financial precision rules, unit semantics, cash-flow sign conventions, expiry payoff formulas, strategy/grid conventions, Black-Scholes-Merton theoretical pricing and Greeks contracts, volatility analytics conventions, market-data normalization boundaries, temporal conventions, and scope boundaries enforced by OptionsLab through Phase 7.3.

---

## 1. Monetary Precision & Numerical Computation Boundary

### A. Domain Monetary Values (`Decimal`)
- All monetary quantities, prices, strikes, premiums, transaction costs, contract quantities, multipliers, expiry payoffs, and public net P&L outputs in `core/` use `decimal.Decimal` as their domain representation. Where exact analytical strategy calculations require rational arithmetic, Phase 3 converts validated Decimal inputs to `fractions.Fraction` internally; the corresponding public summary values are converted back to Decimal under the documented precision policy.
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

### D. Black-Scholes-Merton Theoretical Pricing Engine (Phase 4)
- **Scope & Style**: Non-dividend-paying ($q = 0$) Black-Scholes-Merton (BSM) European call and put option pricing with continuously compounded risk-free rate $r$ (positive, zero, or negative) and positive spot/strike ($S > 0, K > 0$). Contract integration strictly enforces `ExerciseStyle.EUROPEAN`.
- **Standard Normal CDF ($N(x)$)**: Evaluated directly in pure `Decimal` using an isolated 50-digit working precision context (`Emin = -999,999`, `Emax = 999,999`, working subnormal floor `Etiny = -1,000,048`): positive-term Taylor series for $\operatorname{erf}(x/\sqrt{2})$ when $|x/\sqrt{2}| < 6$ and modified Lentz continued fraction for $\operatorname{erfc}(|x/\sqrt{2}|)$ when $|x/\sqrt{2}| \ge 6$ (with Machin-derived $\pi$ cached in module scope), rounded once to `CALCULATION_DECIMAL_PRECISION = 28` (`ROUND_HALF_EVEN`, public subnormal floor `Etiny = -1,000,026`). Inputs with $|x| > 2200$ short-circuit prior to division by $\sqrt{2}$ and squaring $u^2$ (returning `1` for $x > 0$ and `0.00` for $x < 0$) without raising `Overflow`, while every representable negative-tail probability down to the public subnormal threshold ($|x| \approx 2145.991$, including normal values through $|x| \approx 2145.96$ and subnormal values through `1E-1000026`) is preserved. No `float`, `math`, `scipy`, or `numpy` calls occur in production pricing calculations.
- **Pinned Internal, Public, and Invariant `Decimal` Contexts & Trap Policy (Caller-Independent)**: All Phase 4 calculations and model invariant validators construct fresh isolated `Decimal` contexts (`ROUND_HALF_EVEN`, `Emin = -999,999`, `Emax = 999,999`) with explicit trap maps rather than inheriting caller context defaults:
  - Internal BSM arithmetic (`_working_decimal_context()`, `prec = 50`), constant initialization (`_normal_constants_55()`, `prec = 65` / `55`), and public rounding (`_public_decimal_context()`, `prec = 28`) explicitly trap `[InvalidOperation, DivisionByZero, Overflow]` and disable `[Inexact, Rounded, Underflow, Subnormal, Clamped, FloatOperation]`. Genuine overflow/domain errors (including overflow of `rate * time_to_exp` inside `_discount_factor_working()`) are translated to `PricingCalculationError`, preserving the distinction for $T > 0$ between discount-factor overflow ($r < 0$) and underflow to zero ($r > 0$).
  - Model invariant validation (`_invariant_validation_context()`, `prec >= 128`) explicitly traps `[InvalidOperation, DivisionByZero]` and disables `Overflow` plus rounding/underflow/precision traps so extreme manual inputs convert arithmetic overflow cleanly into `DomainValidationError` rather than leaking raw `decimal.Overflow`. Public Phase 4 outputs and validation behavior remain identical regardless of caller `prec`, `Emin`, `Emax`, rounding mode, or trap settings.
- **Independent 50-to-28 Rounding Consistency Bounds**: Because public `Decimal` fields on `BsmPricingResult` and `PutCallParityResult` are computed in 50-digit arithmetic and rounded independently to 28 significant digits (`ROUND_HALF_EVEN`), cancellation can make `time_value` differ slightly from `theoretical_price - intrinsic_value` (or `residual` differ slightly from `call_minus_put - forward_intrinsic_parity`) by at most the sum of the analytical `ROUND_HALF_EVEN` half-ULP bounds across the participating fields. Model validators enforce those exact ULP-derived bounds rather than exact equality or arbitrary tolerances.
- **Boundary Limits**:
  - **At Expiration ($T = 0$)**: Discount factor $e^{-rT} = 1$, $d_1 = d_2 = \text{None}$, theoretical price equals immediate intrinsic value ($\max(S - K, 0)$ for calls, $\max(K - S, 0)$ for puts), and `time_value = 0`.
  - **Zero Volatility ($\sigma = 0, T > 0$)**: Deterministic discounted forward payoff: $\max(S - K e^{-rT}, 0)$ for calls and $\max(K e^{-rT} - S, 0)$ for puts, with $d_1 = d_2 = \text{None}$. `calculate_d1_d2` explicitly rejects $T = 0$ or $\sigma = 0$ because $\sigma \sqrt{T} = 0$.
- **Signed Time Value**: `time_value = theoretical_price - intrinsic_value` is stored signed without clamping at zero; deep-in-the-money European puts with $r > 0$ (and deep-ITM calls with $r < 0$) carry negative theoretical time value because early exercise is prohibited.
- **Put-Call Parity**: Validated via $C - P = S - K e^{-rT}$ with configurable non-negative `tolerance` (default `Decimal("1e-12")`).

### E. Analytical Greeks Engine & Domain Contracts (Phase 5)
- **Strictly Interior Domain**: Analytical Greek APIs and models (`core/greeks.py`, `BsmGreeksResult`, `PositionGreeksResult`) require $S > 0, K > 0, T > 0, \sigma > 0$, and finite $r$ because $\Delta, \Gamma, \Theta, \mathcal{V}, \rho$ have non-differentiable kinks or Dirac singularities at $T = 0$ and $\sigma = 0$.
- **Numerical Evaluation & Scaled Arithmetic**: Analytical Greeks (`standard_normal_pdf`, `calculate_bsm_greeks`, `calculate_delta`, `calculate_gamma`, `calculate_theta`, `calculate_vega`, `calculate_rho`, `calculate_bsm_contract_greeks`, `calculate_position_greeks`) execute purely in `Decimal` using arbitrary-exponent scaled interval arithmetic (`_SVal`) with adaptive precision (`200` to `2,200` digits) and strict 28-digit `ROUND_HALF_EVEN` midpoint resolution, preventing premature intermediate underflow/overflow on extreme tails (`exp(-d_1^2/2)` and `exp(-rT)`) and avoiding intermediate $\sigma^2$ overflow.
- **Unscaled Canonical Stored Units & Scaled Convenience Views**:
  - `delta`: dimensionless option value change per `+1.00` underlying move (`N(d1)` in `[0, 1]` for long calls, `-N(-d1)` in `[-1, 0]` for long puts).
  - `gamma`: curvature per squared underlying-price unit ($\ge 0$ per unit, option-type invariant).
  - `theta`: signed calendar-time decay $-\partial V / \partial T$ in `currency` per `1.00` year (`theta_per_calendar_day` divides by `365`, ACT/365).
  - `vega`: sensitivity per `1.00` decimal volatility change ($\ge 0$ per unit, option-type invariant; `vega_per_one_pct` divides by `100`).
  - `rho`: sensitivity per `1.00` decimal continuously compounded rate change (`rho_per_one_pct` divides by `100`; call uses $N(d_2)$, put uses $-N(-d_2)$).
- **Linear Position Scaling**: `PositionGreeksResult` scales working-precision per-unit Greeks linearly by `signed_exposure_units = direction_sign * quantity * multiplier` (`+1` for `LONG`, `-1` for `SHORT`) before single public 28-digit rounding, applying `multiplier` once and excluding `entry_premium` and `transaction_cost`.
- **Invariant Validation Context & Resource Boundary**: Cross-field invariants (`d1 - d2`, Gamma–Vega, exposure scaling) use wide-exponent `_invariant_validation_context` (`MIN_EMIN..MAX_EMAX`, `Overflow` untrapped + explicit `.is_finite()` checks) with separate input working bounds (`_input_working_bound`) and 28-digit public output bounds (`_output_rounding_bound`). To bound resource usage without truncating caller inputs, all `Decimal` fields on `BsmGreeksResult`, `PositionGreeksResult`, and public Greeks APIs enforce `MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS = 1,000` digits (`DomainValidationError` on larger significands), bounding `_invariant_precision()` to `[170, 1,050]` and keeping `_safe_upper_add()` (`_MAX_SAFE_ADD_PRECISION = 10,000`) within its exact proof regime.

### F. Historical Volatility & Implied Volatility Engine (Phase 6 Stage 6.2)
- **Historical Volatility**: Evaluates continuously compounded log returns $r_i = \ln(P_i / P_{i-1})$ ($n = N - 1 \ge 2$ returns from $N \ge 3$ positive prices) via pure-`Decimal` exponent-factored `atanh` reduction at `70` working digits and two-pass centered Bessel-corrected sample variance $s^2 = \frac{1}{n-1}\sum (r_i - \bar{r})^2$. Periodic and annualized volatilities ($\sigma_{\text{annual}} = \sqrt{A}\,\sqrt{s^2}$) are rounded once to 28 significant digits (`ROUND_HALF_EVEN`).
- **Annualization & Timestamp Spacing**: `annualization_factor` defaults to `Decimal("252")` periods/year; the caller is responsible for choosing an `annualization_factor` matching the series frequency (`52`, `12`, `365`, etc.), and OptionsLab never silently infers observation frequency. Timestamped `PriceObservation` series enforce strictly increasing UTC instants with exact equal `timedelta` spacing (preserving exact intervals across every rolling window $W \ge 2$ returns); raw scalar price sequences record `observation_spacing_verified = False`.
- **Implied Volatility**: Solves $V_{\text{BSM}}(S, K, T, r, \sigma) = V_{\text{market}}$ for European non-dividend calls and puts ($S > 0, K > 0, T > 0$, finite $r$, $V_{\text{market}} \ge 0$) reusing `calculate_bsm_price`, `calculate_discount_factor`, and `calculate_vega`.
  - **Theoretical Bounds**: Call bounds $[\max(0, S - K e^{-rT}), S)$; Put bounds $[\max(0, K e^{-rT} - S), K e^{-rT})$. Prices below the lower bound or greater than/equal to the upper bound raise `PricingCalculationError`.
  - **Exact Lower-Bound Convention**: When $V_{\text{market}} == V_{\min}$, returns $\sigma_{\text{imp}} = 0.00$, `is_exact_lower_bound = True`, `iterations = 0`, and `residual = 0.00`. Rounded 28-digit market prices cannot always distinguish $\sigma = 0$ from sufficiently small positive volatility.
  - **Safeguarded Solver & Plateau Handling**: Expands `[lo, hi]` with strict `f(lo) < 0 < f(hi)` sign separation and uses safeguarded Newton–Raphson with unconditional bisection fallback (`ImpliedVolatilityConfig` defaults: `vol_tolerance=1e-12`, `price_abs_tolerance=1e-14`, `price_rel_tolerance=1e-12`, `min_volatility=1e-12`, `max_volatility=100`, `max_iterations=100`). Zero-residual plateaus wider than `vol_tolerance * max(1, sigma)` fail explicitly with `PricingCalculationError`. Final converged candidates are rounded to 28 digits, verified within the final bracket, and re-evaluated through `calculate_bsm_price` against combined price tolerance.

### G. Volatility Smile, Skew & Surface Analytics (Phase 6 Stage 6.3)
- **Smile Construction (`build_volatility_smile`)**:
  - **Contract Homogeneity & Quote Resolution**: Requires a non-empty sequence of European `OptionQuoteInput` items sharing `underlying_asset_id`, `option_type`, `currency`, and `expiration_date`, with unique positive strikes (`CurrencyMismatchError` on currency mismatch; `DomainValidationError` on other homogeneity or duplicate-strike violations). `MarketQuote` items default to `QuotePriceSource.MID` when neither item-level nor smile-level `price_source` is set, and reject conflicting item vs. smile `price_source` values or `QuotePriceSource.EXPLICIT` on a `MarketQuote` with `QuoteConsistencyError`.
  - **Quote-Quality & Age Policy**: Accepts `DataQualityStatus.VALID`; accepts `STALE` only when `allow_stale_quotes=True`; unconditionally rejects `INDICATIVE`, `PARTIAL`, and `SUSPECT` (`QuoteConsistencyError`). Rejects future quotes (`quote_timestamp > valuation_timestamp`) and quotes exceeding `max_quote_age_seconds` (exact microsecond comparison).
  - **ACT/365F Maturity Window**: Validates `valuation_timestamp.date() <= expiration_date` and enforces that `time_to_expiration` lies within the ACT/365F (`31,536,000` seconds/year) interval `[T_min, T_max]` spanned by the expiration calendar date in UTC, plus 28-digit half-ULP slack.
  - **Per-Strike Metrics**: Solves implied volatility per strike via `calculate_implied_volatility`, computes `moneyness = S / K` and `log_moneyness = ln(S / K)` at `70` working digits (pure-`Decimal` exponent-factored `atanh` reduction), and rounds public outputs to 28 significant digits (`ROUND_HALF_EVEN`). Points are sorted strictly ascending by `strike_price`.
- **Skew & Butterfly Metrics (`calculate_volatility_skew`)**:
  - **Exact Strike Matching**: Selects wings by exact `strike_price` match only (no interpolation or nearest-strike fallback). Omitting both `low_strike` and `high_strike` uses the extreme smile endpoints (`points[0]` and `points[-1]`, requiring $\ge 2$ points); partial wing specification is rejected (`DomainValidationError`).
  - **Formulas**:
    - `strike_skew = IV(K_low) - IV(K_high)`
    - `log_moneyness_slope = (IV(K_high) - IV(K_low)) / ln(K_high / K_low)`
    - **ATM & Butterfly**: When `atm_strike` is omitted, selects the point with exact `strike_price == smile.spot_price` if present (otherwise `atm_strike=None`, `atm_iv=None`, `butterfly_spread=None`). When `atm_strike` is explicitly supplied, requires exact membership in `smile.points` (without imposing an artificial between-the-wings constraint). When an ATM point exists: `butterfly_spread = 0.5 * (IV(K_low) + IV(K_high)) - IV(K_atm)`.
- **Surface Construction (`build_volatility_surface`)**:
  - Requires a non-empty sequence of `VolatilitySmile` slices sharing `underlying_asset_id`, `option_type`, `currency`, `spot_price`, and `valuation_timestamp` (`CurrencyMismatchError` on currency mismatch; `DomainValidationError` on other mismatches or duplicate `expiration_date`). Sorts slices ascending by `expiration_date` without mutating the input sequence, enforces strictly increasing `time_to_expiration`, and preserves each slice's `risk_free_rate` and strike grid verbatim.
- **No Interpolation / Extrapolation & Limitations**: Missing strikes on asymmetric smiles or missing expiries on surfaces are never interpolated, smoothed, or extrapolated. Phase 6 does not include local/stochastic volatility models, parametric SVI/SABR fitting, or external market-data adapters.

---

## 5. Phase 7 Market Data Normalization, Latency & Analytics Integration (`market_data/`)

- **Adapter-Boundary Decimal Conversion**: Raw external provider values (`Decimal`, `int`, numeric `str`, or finite JSON `float`) are converted to finite `Decimal` (`Decimal(str(x))` for `float`) strictly inside `market_data/normalization.py` before entering `core/` models or engines; `bool`, `NaN`, `Infinity`, and blank strings raise `ProviderDataNormalizationError`.
- **Non-Fabrication & Contract Fidelity**: Missing `bid`, `ask`, `last_price`, `bid_size`, `ask_size`, `volume`, `open_interest`, and `adjusted_close` remain `None` (never zero-filled). `OptionContract` requires explicit `multiplier > 0` and preserves true `exercise_style` (`AMERICAN` options are never relabeled as `EUROPEAN`).
- **Observed vs. Provider-Reported vs. Computed Values**: Observed market quotes (`MarketQuote`, `OHLCVBar`, `UnderlyingQuote`), provider-reported analytics (`OptionChainEntry.provider_*`), and OptionsLab theoretical calculations (`BsmPricingResult`, `BsmGreeksResult`, `VolatilitySmile`, `VolatilitySkewResult`, `VolatilitySurface`) remain strictly separated.
- **Timezone & Latency Discipline**: Naive timestamps are rejected unless an explicit provider timezone (`default_tz`) is supplied at normalization time for UTC conversion. `DELAYED` quotes require `delay_seconds > 0`; `REAL_TIME` is never inferred from missing delay metadata.
- **Caching, Timeouts & Staleness**: `MarketDataService` evaluates `StalenessPolicy` on quotes and option chains before caching and keys caches by `(provider_id, symbol, interval, start, end)` / `(provider_id, symbol, expiration_date)` (with shared-cache symbol invalidation) so stale or timed-out responses are never cached. `TimeoutPolicy.total_timeout_seconds` is enforced end-to-end across rate-limit waits, deadline-bounded provider-lock acquisition, retry backoffs, attempt boundaries, and post-return deadline verification; concurrent calls sharing a `TimeoutAwareMarketDataProvider` are serialized across `apply_timeout_policy()` and provider execution via a deadline-bounded provider-scoped `RLock` registry (weakref/service-lifetime-tracked to avoid unsafe `id()` reuse or permanent lock retention, with a 256-entry bounded LRU fallback only for unowned non-weak-referenceable providers; synchronous providers without `TimeoutAwareMarketDataProvider` cannot be forcibly preempted mid-call). `build_volatility_smile_from_chain` and `build_volatility_surface_from_chain` independently validate `chain.underlying_quote` quality (`INDICATIVE`, `PARTIAL`, `SUSPECT` always rejected; `STALE` gated by `allow_stale_quotes`) and age against `chain.valuation_timestamp` before extracting observed spot.
- **Instrument Master Registry & Upstox Normalization (Stage 7.4.3)**:
  - **Verified Sources (`2026-12-17`)**: Normalized against official Upstox BOD Instrument documentation (`https://upstox.com/developer/api-documentation/instruments/`), the Upstox Field Pattern Appendix (`https://upstox.com/developer/api-documentation/appendix/`), and Expired Option Contracts reference (`https://upstox.com/developer/api-documentation/get-expired-option-contracts/`). Supports offline ingestion of JSON arrays and bounded gzip streams (`NSE.json.gz` / `complete.json.gz`, default caps `64 MiB` compressed / `128 MiB` decompressed / `500,000` records).
  - **Upstox Field Mapping & Precision**: Maps the 11 documented Upstox Field Pattern Appendix segments (`NSE_EQ`, `NSE_FO`, `NSE_INDEX`, `NSE_COM`, `NCD_FO` → `NSE`; `BSE_EQ`, `BSE_FO`, `BSE_INDEX`, `BCD_FO` → `BSE`; `MCX_FO`, `MCX_INDEX` → `MCX`), rejecting exchange/segment mismatches with `ProviderDataNormalizationError` and undocumented segments (such as `CDE_FO` or `NCDEX_FO`) with `UnsupportedInstrumentError`. Strictly validates `instrument_key` as `<SEGMENT>|<TOKEN>` (single `|`, exact segment prefix match, non-empty token matching `[A-Za-z0-9_ ]+` per the Upstox Field Pattern Appendix, no leading/trailing whitespace or control characters). Maps `instrument_type` (`EQ`→`EQUITY`, `INDEX`→`INDEX`, `ETF`→`ETF`, `FUT`/`FUTIDX`/`FUTSTK`→`FUTURE`, `CE`/`PE`→`OPTION`), `trading_symbol`, `exchange_token`, `underlying_key`/`underlying_symbol`, `strike_price` (positive finite `Decimal`, never binary float for normalized output), `lot_size` (`multiplier` strictly required positive integer for derivatives), `tick_size` & `freeze_quantity` (stored raw without unverified unit scaling), and `expiry` (`YYYY-MM-DD` or epoch milliseconds interpreted in `Asia/Kolkata` `+05:30` to exact exchange calendar `date`).
  - **Strict Non-Fabrication**: Because Upstox BOD JSON rows omit `exercise_style` and `currency`, `CanonicalInstrumentRecord` stores them as `None` unless explicitly supplied; `OptionContract` conversion requires callers to supply explicit `exercise_style` and `currency` rather than guessing `EUROPEAN` or `INR`. Similarly, expiry-bearing rows ingested without `reference_date` and without an explicit provider `status` are assigned `InstrumentStatus.UNKNOWN` rather than fabricating `ACTIVE` (non-expiring spot rows default to `ACTIVE`).
  - **Duplicate, Ambiguity & Lifecycle Policy**: Upstox status resolution follows deterministic precedence: `suspended` flag / `suspended_keys` (`SUSPENDED`) > `is_active=False` (`INACTIVE`) > explicit non-ACTIVE `status` (`EXPIRED`, `SUSPENDED`, `INACTIVE`, `UNKNOWN`) > `expiry_date < reference_date` (`EXPIRED`, overriding stale `"ACTIVE"`) > explicit `"ACTIVE"` or `expiry_date >= reference_date` (`ACTIVE`) > `UNKNOWN` (when `reference_date` is omitted for expiry-bearing records). `InstrumentRegistry` enforces uniqueness by `(exchange, instrument_key)` (`reject` default or `deduplicate_identical` for exact matches; conflicts fail atomically without mutating state), raises `AmbiguousInstrumentError` when symbol/token/option lookups match multiple records, explicitly retains `EXPIRED`/`SUSPENDED`/`INACTIVE`/`UNKNOWN` rows alongside `ACTIVE` rows (`include_inactive=False` excludes all non-`ACTIVE` statuses and, when `reference_date` is provided to `resolve_option_contract()`, also excludes `expiration_date < reference_date`), and raises `UnsupportedInstrumentError` for unmapped instrument types/segments (optionally skippable during batch ingestion).
  - **Offline Testing & Exclusions (Stage 7.4.3)**: Run offline unit/integration suites via `.venv\Scripts\python.exe -m pytest tests/unit/test_instrument_registry.py tests/unit/test_upstox_instruments.py tests/integration/test_upstox_registry_integration.py`.
- **Live Upstox REST Provider Integration (Stage 7.4.4)**:
  - **Verified Endpoints (`2026-12-18`)**: `GET /v3/market-quote/quotes`, `GET /v3/historical-candle/{instrument_key}/{unit}/{interval}/{to_date}/{from_date}`, `GET /v2/option/chain`, `GET /v2/market/status/{exchange}`, and `GET /v2/user/profile` under `https://api.upstox.com` (`50 req/s`, `500 req/min`, `2000 req/30min`, `UDAPI10005` rate limits; `UDAPI100050` invalid-token errors trigger immediate `AccessTokenProvider` invalidation).
  - **Registry-Backed Resolution & Non-Fabrication**: Underlying lookup resolves exact `instrument_key` (`|`), trading symbol, derivative `underlying_key` aliases, or unambiguous `short_name` / `exchange_token` against `InstrumentRegistry` (blocking `EXPIRED`/`SUSPENDED`/`INACTIVE`/`UNKNOWN` records and surfacing `AmbiguousInstrumentError` when unscoped). Missing `currency`, `exercise_style`, `multiplier`, or observable prices are rejected rather than fabricated; empty zero depth levels (`price=0, quantity=0`) normalize to `None`; REST quotes report `TradingSessionStatus.UNKNOWN` unless explicitly available; and Upstox `option_greeks` remain isolated in `OptionChainEntry.provider_*`.
  - **Timezones & Historical Ordering**: Exchange dates and naive timestamps use `Asia/Kolkata` (`+05:30`) converted deterministically to UTC; V3 historical candle paths request `[from_date, to_date]` in IST calendar dates (`to_date` before `from_date`), sort newest-first Upstox bars ascending, filter to exact `[start_utc, end_utc]`, reject duplicate timestamps, and leave `adjusted_close=None`.
  - **Exclusions**: Interactive Upstox OAuth login UI, WebSocket streaming, and background BOD/scrip-master refresh remain deferred to Stage 7.4.6+.
- **Angel One SmartAPI Live Provider Integration (Stage 7.4.5)**:
  - **Contract Specification & Scrip Master Normalization**: `OpenAPIScripMaster.json` reports F&O option strikes and instrument `tick_size` scaled by `100` (paise / 1e-2 units); normalization divides by exact `Decimal("100")` without float conversion. Unknown expiry lifecycles default to `UNKNOWN` unless a `reference_date` is provided (`EXPIRED` vs `ACTIVE`), and undocumented exercise styles or lot/multiplier metadata are never fabricated.
  - **Authentication & Secret Handling**: Interactive login fields (`clientcode`, MPIN/password, `totp`) are accepted strictly as ephemeral `login_with_credentials(...)` parameters wrapped in `SecretStr` and are never persisted in plaintext settings or logged; session tokens (`jwt_token`, `refresh_token`, `feed_token`) and `api_key` are redacted alongside `X-PrivateKey` headers.
  - **Documented API Limitations (No Fabrication)**: SmartAPI does not expose a unified native REST option-chain endpoint returning option bid/ask/LTP quotes, open interest, and underlying spot across strikes (`optionGreek` returns Greeks/IV/volume only), so `AngelOneMarketDataProvider.capabilities.supports_option_chains = False` and `get_option_chain()` raises `ProviderUnavailableError` explicitly. Historical candles (`getCandleData`) support `ONE_MINUTE`, `FIVE_MINUTE`, `FIFTEEN_MINUTE`, `ONE_HOUR`, and `ONE_DAY`; `1wk` and `1mo` intervals raise `ProviderUnavailableError` explicitly.
  - **Multi-Provider Failover Semantics**: `FailoverMarketDataProvider` performs read-only deterministic single-pass failover across ordered candidate providers, skips providers lacking required capability/interval support (when `skip_unsupported_capability=True`), preserves the originating responding provider's `.source` / `.provider_id` metadata verbatim, and enforces bounded per-request `TimeoutPolicy` budgets without mutating cross-provider payloads.
- **Real-Time WebSocket Streaming (Stage 7.4.6)**:
  - **Delivery & Backpressure Honest Accounting**: Live exchange/broker WebSocket feeds (`UpstoxWebSocketStreamAdapter`, `AngelOneWebSocketStreamAdapter`) are NOT assumed lossless (`lossless_delivery=False`). Incoming ticks enter strictly bounded buffers (`StreamQueueConfig`); any dropped tick increments `ticks_dropped` and emits an observable `StreamStatusEvent(DROPPED)` (`DROP_OLDEST`, `DROP_NEWEST`, or fail-fast `RAISE_OVERFLOW`).
  - **Provider Wire Protocols & Explicit Exclusions**:
    - **Upstox Market Data Feed V3**: Authorizes single-use `wss://` endpoints via `GET /v3/feed/market-data-feed/authorize` and decodes binary Protobuf frames (`ltpc`, `full`, `option_greeks`, `full_d30`, up to `5,000` keys and `2` Standard / `5` Plus concurrent connections). Exchange timestamps (`ltt` / `currentTs` epoch ms) remain strictly separate from client `received_at`, and streamed `optionGreeks` remain isolated in `StreamTickEvent.provider_*`.
    - **Angel One SmartAPI WebSocket 2.0**: Connects to `wss://smartapisocket.angelone.in/smart-stream` (`Authorization`, `x-api-key`, `x-client-code`, `x-feed-token`; max `3` concurrent connections and `1,000` `(mode, token)` subscriptions; `"ping"`/`"pong"` heartbeats) and decodes little-endian binary packets for `LTP` (`1`), `QUOTE` (`2`), and `SNAP_QUOTE`/`FULL` (`3`, best-5 depth + OI). Currency derivatives (`CDS` / `exchangeType=13`) divide integers by exact `Decimal("10000000")` while all other segments divide by `Decimal("100")`. Because SmartAPI WS v2 does not stream Option Greeks or 30-level depth, `OPTION_GREEKS` and `FULL_D30` are rejected explicitly (`supports_option_greeks=False`).

---

## 6. Explicitly Deferred Functionality

The following capabilities remain deferred to subsequent authorized phases:
- Automated Upstox OAuth login UI and scheduled BOD/scrip-master refresh (Stage 7.4.7+).
- Portfolio-level multi-underlying risk aggregation, correlation matrices, and cross-asset VaR/Expected Shortfall (Phase 9).
- Volatility surface interpolation/extrapolation, dividend-adjusted BSM, binomial trees, database persistence, and Streamlit payoff charts.

---

## 7. Phase 8 (Stages 8.2–8.3) Strategy Greeks & Deterministic Scenario Conventions (`core/risk.py`, `core/scenario.py`)

- **Strategy Greeks Aggregation (Stage 8.2 — `calculate_strategy_greeks`)**:
  - Reuses Phase 5 `calculate_position_greeks` per leg (`signed_exposure_units = direction_sign * quantity * multiplier` applied strictly once; `entry_premium` and `transaction_cost` excluded) and sums leg Greeks across `0..n-1` inside an isolated wide-exponent `Decimal` context before single 28-digit `ROUND_HALF_EVEN` rounding.
  - Requires explicit `LegMarketContext` per leg with strictly interior $T > 0$ and $\sigma > 0$; rejects `STALE` contexts unless `allow_stale_contexts=True` and unconditionally rejects `INDICATIVE`/`PARTIAL`/`SUSPECT` (`QuoteConsistencyError`). Supports non-uniform expirations and non-uniform multipliers via explicit `RiskEstimationFlag` markers.
- **Deterministic Scenario Factor Conventions (Stage 8.3 — `core/scenario.py`)**:
  - **Spot Shocks (`ShockMode`)**: `ABSOLUTE` shifts $S_s = S_0 + \Delta S$; `RELATIVE` scales $S_s = S_0(1 + \delta_S)$ (decimal fraction, e.g., `-0.10` = `-10%`). Resulting $S_s \le 0$ is rejected (`RiskValidationError`).
  - **Volatility Shocks (`ShockMode`)**: `ABSOLUTE` adds $\Delta \sigma$ (decimal volatility units, e.g., `+0.05` = +5 vol points); `RELATIVE` scales $\sigma_{i,s} = \sigma_{i,0}(1 + \delta_\sigma)$ per leg (`>= 0`). Negative shocked volatility is rejected (`RiskValidationError`).
  - **Rate Shocks (`RateShockUnit`)**: `BASIS_POINTS` converts $\Delta r = \text{value} / 10{,}000$; `DECIMAL` adds $\Delta r$ directly.
  - **Calendar Time Advancement (`ACT/365`)**: Non-negative `horizon_calendar_days` advances calendar time by $\Delta t = \text{days} / 365$, reducing remaining time $T_{i,s} = T_{i,0} - \Delta t$.
  - **Exact Expiration Horizon Boundary**: Enforced via exact comparison `horizon_calendar_days <= 365 * T_{i,0}` (`RiskConsistencyError` if strictly greater, rejecting horizons beyond any leg's maturity). When `horizon_calendar_days == 365 * T_{i,0}`, leg $i$ settles deterministically at expiry (`remaining_time_to_expiration = 0.00`, `settled_at_expiry = True`) via Phase 2 expiry payoff.
  - **Mark-to-Model vs. Inception P&L**: Forward scenario risk reports `mark_to_model_pnl = V_s - V_0` separately from `inception_net_pnl = V_s + CF_0`.
  - **Grid Order & Resource Limits**: Multi-factor grids (`ScenarioGridSpec`) reject empty axes, duplicate axis shocks, and Cartesian products exceeding `MAX_SCENARIO_GRID_POINTS = 10_000` (`MAX_SCENARIO_AXIS_LENGTH = 10_000`) prior to allocation, preserving deterministic lexicographic order `(spot -> vol -> rate -> time)`.
- **Second-Order Taylor P&L Attribution (`calculate_taylor_pnl_attribution`)**:
  - Uses baseline `StrategyGreeksSummary` units (`delta` per `+1.00` spot, `gamma` curvature, `vega` per `1.00` decimal vol, `theta = -dV/dT = dV/dt` per `1.00` year, `rho` per `1.00` decimal rate):
    $$\Delta P \approx \Delta_{\text{net}}\,\Delta S + \tfrac{1}{2}\Gamma_{\text{net}}(\Delta S)^2 + \sum_{i} \mathcal{V}_i\,\Delta\sigma_i + \Theta_{\text{net}}\,\Delta t + \rho_{\text{net}}\,\Delta r$$
  - Cross terms (`Vanna`, `Volga`, `Charm`, `Veta`, `Vera`) and higher-order derivatives are explicitly omitted and documented in `omitted_cross_terms` and `higher_order_residual = mark_to_model_pnl - total_estimated_pnl`.

## 8. Phase 8 (Stage 8.4) VaR & Expected Shortfall Conventions (`core/risk.py`)

- **Loss Sign & Cash-Flow Convention**: Portfolio loss is strictly $L = V_0 - V_{\text{future}} = -\text{PnL}_{\text{MTM}}$. Entry premiums and transaction costs are excluded from MTM VaR/ES; profitable tails yield negative `var_loss`/`expected_shortfall_loss` without clamping to zero.
- **Empirical Quantiles & Coherent Expected Shortfall (`compute_empirical_var_es`)**:
  - `EMPIRICAL_LOWER`: Order statistic $k^* = \lceil \alpha N \rceil$ paired with exact Acerbi–Tasche convex tail weighting $\text{ES}_\alpha = \frac{(k^* - \alpha N)L_{(k^*)} + \sum_{i=k^*+1}^N L_{(i)}}{(1 - \alpha)N}$, guaranteeing $\text{ES}_\alpha \ge \text{VaR}_\alpha$ for all sample sizes and fractional $(1-\alpha)N$.
  - `LINEAR_TYPE_7`: Hyndman–Fan Type 7 piecewise-linear quantile $1 + \alpha(N - 1)$ paired with the exact integral $\frac{1}{1-\alpha}\int_\alpha^1 q_{\text{T7}}(p)\,dp$ over linear knot segments.
- **Historical Simulation (`calculate_historical_var_es`)**: Full BSM / Phase-2 expiry revaluation over exact historical spot ratios $S_0(P_{\text{end}}/P_{\text{start}})$ or 55-digit `Decimal.exp()` compounded return blocks (`NON_OVERLAPPING` default vs. explicit `ROLLING_OVERLAPPING` with `OVERLAPPING_HORIZON_RETURNS` warning). Emits `INSUFFICIENT_TAIL_OBSERVATIONS` whenever $(1-\alpha)N < 5$. Rejects `h_cal > min_leg_T` (`RiskConsistencyError`) and settles cleanly at exact `h_cal == T_leg`.
- **Parametric Delta-Normal & Exact 1D Quadratic Delta-Gamma (`calculate_parametric_delta_normal_var_es`, `calculate_parametric_delta_gamma_var_es`)**:
  - Enforces strict interior horizons $h < \min_i T_{i,0}$ (`RiskConsistencyError` on $\ge$).
  - Inverse standard normal $\Phi^{-1}(p)$ evaluated purely in 55–60 digit `Decimal` via Wichura AS 241 / asymptotic tail seeding plus Halley–bisection refinement against `_norm_cdf_working`.
  - Delta-Normal emits `ZERO_DELTA_GAMMA_WARNING` when $\Delta_{\text{net}} = 0$.
  - Delta-Gamma solves the exact 1D quadratic distribution $L(Z) = q_0 + q_1 Z + q_2 Z^2$ via Anderson-bracketed Newton/bisection radial solvers over disconnected convex ($q_2 > 0$) or bounded concave ($q_2 < 0$) tail regions, preserves quadratic $q_2 Z^2$ curvature in near-linear $|Z^*| > 50$ limits without silent Delta-Normal fallback, raises `RiskCalculationError` on convergence/residual failure, and emits `PARABOLA_EXTRAPOLATION_WARNING` when $|Z^*| < 5$ or implied tail spot reaches $\le 0$.

---

## 9. Phase 8 (Stages 8.5–8.6) Monte Carlo Simulation & Market Data Risk Integration (`core/risk.py`, `market_data/service.py`)

- **Pure-Decimal Monte Carlo PRNG & Normal Inversion (`core/risk.py`)**:
  - Uses deterministic seeded `random.Random(seed).getrandbits(64)` dyadic uniform draws $(2b + 1) / 2^{65} \in (0, 1)$ mapped via Wichura AS 241 polynomial seeding and Halley/bisection refinement (`prec >= 38` fast path for $q \ge 10^{-5}$; `prec >= 58` fallback in extreme tails) with zero binary `float`.
  - When `antithetic=True`, odd path counts are explicitly rejected (`RiskConsistencyError`), and $(+Z, -Z)$ pairs share a single quantile evaluation with `standard_error` computed over independent pair averages via scaled two-pass centered variance (`_scaled_two_pass_mean_std_se`).
- **Diagnostic Pricing vs. Physical Risk Simulation**:
  - `calculate_monte_carlo_price` enforces `ProbabilityMeasure.RISK_NEUTRAL`, drifts underlying GBM paths at `risk_free_rate`, and rejects horizon parameters or mismatched physical drift/volatility (`RiskConsistencyError`).
  - `calculate_monte_carlo_var_es` enforces `ProbabilityMeasure.PHYSICAL` with explicit `annualized_drift`, `underlying_volatility`, and `RiskHorizon`. For multi-expiry calendar/diagonal strategies, `_build_mc_event_schedule` constructs strictly sorted unique ACT/365 event times $0 < t_1 < \dots < t_M = h_{\text{cal}}$, settles matured legs via Phase 2 expiry payoff, compounds realized expiry cash flows at per-leg `risk_free_rate` over $(h_{\text{cal}} - T_i)$ without funding charges on $V_0$, and revalues active legs once at $h_{\text{cal}}$ via Phase 4 BSM.
- **Market Data Service Risk & Scenario Bridges (`market_data/service.py`)**:
  - `evaluate_historical_var_from_ohlcv`: Rejects `SUSPECT`/`PARTIAL`/`INDICATIVE` bars unconditionally, rejects `STALE` bars unless `allow_stale_bars=True`, verifies target asset/currency alignment, checks equal bar spacing by default (`require_equal_bar_spacing=True`), optionally checks `adjusted_close` without silent fallback to `close`, enforces optional `max_series_age_seconds`, and delegates directly to `calculate_historical_var_es`.
  - `evaluate_strategy_scenarios_from_chain`: Validates underlying and matched leg quote quality/staleness, matches each leg strictly on exact `(option_type, expiration_date, strike_price)` without nearest-strike or cross-expiry substitution, verifies matching `underlying_asset_id`, `currency`, `exercise_style` (`EUROPEAN`), `settlement_type`, and `multiplier`, requires explicit non-fabricated per-expiry `time_to_expirations` and `risk_free_rates`, inverts implied volatility strictly via Phase 6 `calculate_implied_volatility` (isolating `provider_*` metadata), and delegates to `calculate_strategy_greeks`, `evaluate_strategy_scenario`, and `evaluate_strategy_scenario_grid`.

---

## 10. Phase 9.3 Multi-Asset Alignment, Covariance & PSD Factorization (`core/covariance.py`, `market_data/alignment.py`)

- **Zero-Lookahead Alignment & Transformations**:
  - `EXACT_UTC_TIMESTAMP_INTERSECTION` retains only exact shared UTC timestamps; `TRADING_DATE_CUTOFF` converts UTC observations to explicit per-series IANA trading dates, rejects duplicate local trading dates, excludes post-cutoff observations (`observed_at > cutoff_dt`), verifies strict causal non-overlap across consecutive cutoffs (`observed_at > prev_cutoff_dt`), enforces optional `max_calendar_gap_days`, and never forward-fills or interpolates missing dates.
  - `SPOT_LOG_RETURN` and `FX_LOG_RETURN` use pure-`Decimal` high-precision `_ln_ratio_working` (zero `Decimal.ln()` or binary `float`) with exact cross-multiplication equality detection for constant geometric ratios; `IMPLIED_VOL_CHANGE` and `INTEREST_RATE_CHANGE` use exact additive differences `x_t - x_{t-1}`.
- **Covariance, Correlation & Sample Sufficiency**:
  - Enforces $T_{\text{obs}} \ge \max(K + 5, \text{min\_observations})$ across `SAMPLE_UNBIASED` ($T-1$), `SAMPLE_MLE` ($T$), and finite-sample normalized `EWMA` ($w_t \propto \lambda^{T-1-t} / \sum \lambda^s$ with explicit `demean_ewma`). Constant series receive exact zero variance and `None` correlation (`SINGULAR_COVARIANCE_MATRIX`), avoiding artificial variance fabrication.
- **Complete-Pivoted Cholesky & Symmetric Jacobi**:
  - `compute_pivoted_cholesky` builds $B \in \mathbb{R}^{K \times r}$ ($B B^T = \Sigma$) in canonical factor order with zero diagonal jitter, scans unpivoted Schur residuals $R_{uv} = \Sigma_{uv} - \sum_{s<r} B_{us}B_{vs}$ upon stopping so indefinite matrices (including zero-diagonal traps) fail explicitly with `RiskCalculationError`.
  - `compute_jacobi_eigendecomposition` supports $K \le 60$ using exact algebraic Givens updates ($t = \operatorname{sgn}(\tau)/(|\tau| + \sqrt{1+\tau^2})$) within `prec >= 80` isolated `ROUND_HALF_EVEN` arithmetic without trigonometric calls or indefinite projection; singular PSD matrices report `condition_number=None` alongside `SINGULAR_COVARIANCE_MATRIX`.

---

## 11. Phase 9.4 Portfolio Valuation & Multi-Asset Scenarios (`core/portfolio_risk.py`)

- **Ownership, Lifecycle & Valuation Separation**:
  - Only active `OPEN` standalone positions and `OPEN` strategies enter forward MTM valuation and Greeks aggregation; `CLOSING` strategies with `OPEN` member legs raise `PortfolioConsistencyError`. Closed/expired/exercised/assigned holdings remain excluded from MTM and recorded in `InactiveHoldingRecord`.
  - Preserves strict separation among theoretical BSM value, expiry payoff (`calculate_contract_expiry_payoff` at $T=0$), observed market quote mark, initial signed premium cash flow (`-total_entry_premium` LONG / `+total_entry_premium` SHORT), transaction costs, unrealized P&L, and explicit `PortfolioCashBalance` entries.
- **Local-Before-FX Translation & Cross-Term Identity**:
  - All European option legs are valued in `contract.currency == asset.currency` first (never pre-scaling strike or spot by FX), then translated once to `portfolio.base_currency` via correctly oriented `FxRateQuote` (`quote_currency == portfolio.base_currency`; reversed pairs raise `CurrencyMismatchError`; missing foreign FX raises `MissingRiskMarketDataError`).
  - Scenario P&L preserves the exact discrete identity over options plus cash balances in every currency $c$:
    $$\Delta V_{\text{base}} = \sum_{c}\left[FX_{c,0}\Delta V_c + (FX_{c,s} - FX_{c,0})V_{c,0} + (FX_{c,s} - FX_{c,0})\Delta V_c\right]$$
- **Full Revaluation vs. Approximate Taylor & Deferrals**:
  - `FULL_REVALUATION` reprices all contracts via Phase 4 BSM or Phase 2 expiry payoff at `horizon_calendar_days / 365 == T_0`; `APPROXIMATE_TAYLOR` applies second-order local Taylor deltas plus FX translation, emits `TAYLOR_CROSS_TERMS_OMITTED`, and discloses `CANONICAL_OMITTED_CROSS_TERMS` + `approximation_note`.
  - Stress test suites, crisis replay, `MarketDataService` portfolio pipelines, persistence, UI, and execution remain deferred to Stage 9.6+.

---

## 12. Phase 9.5 Portfolio VaR, Expected Shortfall & Risk Attribution (`core/portfolio_risk.py`)

- **Three Pure-`Decimal` Portfolio Risk Engines**:
  - **Portfolio Historical Simulation (`calculate_portfolio_historical_var_es`)**: Uses aligned multi-asset/FX factor series (`AlignedFactorReturns`, zero lookahead against `valuation_timestamp`), aggregates `bar_horizon_steps` blocks (`NON_OVERLAPPING` or flagged `ROLLING_OVERLAPPING`), revalues options via Phase 4 BSM or Phase 2 expiry payoff at $h_{\text{cal}} == T_i$ in local currency before FX translation plus optional cash FX, rejects $h_{\text{cal}} > \min_i T_i$, and emits `INSUFFICIENT_TAIL_OBSERVATIONS` when $(1 - \alpha) N < 5$.
  - **Portfolio Parametric Delta-Normal (`calculate_portfolio_parametric_delta_normal_var_es`)**: Builds base-currency factor sensitivity vector $g \in \mathbb{R}^K$ (spot dollar-deltas, FX deltas, cash FX deltas, and optional Vega/Rho), validates global PSD structure via Phase 9.3 `compute_pivoted_cholesky`, scales variance by explicit annualized or per-bar $h_{\text{eff}}$ (`prec >= 80`), enforces interior horizon $h < \min_i T_i$, and emits `NON_LINEAR_GAMMA_OMITTED` and multi-currency `FX_CROSS_TERM_OMITTED`.
  - **Multi-Factor Portfolio Monte Carlo (`calculate_portfolio_monte_carlo_var_es`)**: Advances correlated GBM equity spot and FX factors across all portfolio option expirations $0 < t_1 < \dots < t_M = h_{\text{cal}}$ using `compute_pivoted_cholesky` (`B B^T = Sigma`), `rng.getrandbits(64)` dyadic uniforms, antithetic pairs, local expiry settlement compounded at local risk-free rates to $h_{\text{cal}}$, and terminal FX translation, subject to strict pre-execution path, op-budget, and revaluation caps.
- **Exact Euler Attribution, Ties & Leave-One-Out Incremental Risk**:
  - Component ES under Historical/MC uses tie-group-averaged discrete Euler weights (`EMPIRICAL_LOWER` and linear-knot `LINEAR_TYPE_7`) ensuring permutation invariance and exact $\sum_i \text{CES}_i = \text{ES}_\alpha$ on exhaustive partitions without forced scaling; Parametric Delta-Normal computes analytical $\text{Cov}(L_i, L_p)/\sigma_p$ Euler VaR/ES.
  - Incremental VaR/ES (`Risk(P) - Risk(P \ {i})`) uses exact leave-one-out portfolio revaluation on identical scenario/path losses; genuine hedge assets may carry negative Component ES and negative Incremental risk while reporting positive Standalone risk. Herfindahl concentration (`hhi_risk_concentration`) uses absolute component ES magnitude shares bounded cleanly in $[0, 1]$.

---

## 13. Phase 9.6 Portfolio Stress Testing & Reverse Search (`core/_portfolio_stress.py`, `core/portfolio_risk.py`)

- **Deterministic Non-Probabilistic Stress Principle (`has_statistical_probability = False`)**:
  - Deterministic hypothetical and historical stress scenarios do not carry calibrated likelihoods or risk-neutral/physical drift calibration; `has_statistical_probability=True` is rejected by schema validators. Optional `covariance_z_scores` use $\Delta x_i / \sqrt{\Sigma_{ii}}$ strictly as dimensionless scale references when a `CovarianceMatrixSpec` is supplied.
- **Factor Resolution Precedence & Economic FX Invariant**:
  - Log-return spot and FX shifts use high-precision working `exp(r)` multipliers (`S_0 * exp(lr)` and `FX_0 * exp(lr)`); additive `IMPLIED_VOL_CHANGE` resolves per contract via exact precedence `contract_id > tenor_bucket > asset_id > 0` (`HETEROGENEOUS_VOLATILITY_SHOCK` emitted when strikes/tenors on the same asset differ); `INTEREST_RATE_CHANGE` resolves per currency rejecting ambiguous multiple tenors.
  - FX shocks must orient `<non_base>/<base>` (`quote_currency == portfolio.base_currency`); reversed pairs raise `CurrencyMismatchError`.
  - Options settle via Phase 2 expiry payoff at exact `horizon_calendar_days / 365 == T_0`, reprice via Phase 4 BSM for $h < T_0$, and reject post-expiry horizons ($h > T_0$). When uniform asset vol and `include_cash_in_fx_risk=True` hold, outcomes match Phase 9.4 `evaluate_portfolio_scenario` full revaluation identically, preserving exact `local + FX + cross == portfolio_mtm_pnl_base` and subtracting `liquidity_slippage_penalty_base` strictly at the portfolio stressed total level.
- **Historical Replay, Sensitivity & Bounded 1D-Ray Reverse Stress**:
  - `build_historical_crisis_scenario_from_returns` accumulates continuous additive log returns ($\sum r_t$) and additive vol/rate changes over closed intervals `[start_period_index..end_period_index]` on `AlignedFactorReturns` and tags `FULL_FACTOR_REPLAY` vs. `PARTIAL_FACTOR_REPLAY` (unshocked active factors or `omitted_market_factors` remain fixed at baseline rather than fabricated).
  - `find_reverse_stress_scenario` performs a deterministic uniform scan over `[min_scale, max_scale]` followed by bracketed bisection strictly along the caller-supplied 1D ray $s \cdot d$. Multiple sign crossings report `MULTIPLE_SOLUTIONS` (`is_globally_unique=False`) alongside alternate intervals; attainable-boundary shortfalls report `BOUNDARY_REACHED`; `AT_EXPIRATION_BOUNDARY` or unresolved bracket jumps flag `has_discontinuity_near_solution=True` without claiming global minimum-norm optimality.

---

## 14. Phase 9.7 Cross-Module Conventions & Operational Limitations

- **GBM Drift Convention Consistency (`mean_vector` vs. `physical_drift_overrides`)**: Matching Phase 8 (`calculate_monte_carlo_var_es`), Phase 9.5 `calculate_portfolio_monte_carlo_var_es` converts `mean_vector[i] * annual_scale` into annualized arithmetic GBM drift $\mu_i$ and applies the Itô log-price correction $(\mu_i - \frac{1}{2}\sigma_i^2)\Delta t + \Delta W_i$. Callers passing empirical sample log-return means ($\bar{r} = \mathbb{E}[\ln(S_t/S_{t-1})]$) who want expected log drift equal to $\bar{r}\Delta t$ should pass explicit `PortfolioFactorDriftOverride(annualized_drift=...)` equal to $\bar{r}_{\text{ann}} + \frac{1}{2}\sigma_i^2$.
- **Coherent Euler ES vs. Discrete Finite-Sample VaR**: Historical and Monte Carlo Component ES uses tie-averaged Acerbi-Tasche tail weights so $\sum_i \text{CES}_i = \text{ES}_\alpha$ holds identically on exhaustive partitions without forced rescaling; discrete sample VaR quantiles are not inherently subadditive on non-elliptical or short-option books.
- **Explicit Non-Readiness for Unattended Live Trading**: Phase 9 provides pure deterministic analytics and validated scenario/risk infrastructure only. OptionsLab is **NOT** ready for unattended real-money trading without external VaR exception backtesting (e.g., Kupiec/Christoffersen), live forecast error calibration, durable audit persistence, order-management/execution connectivity, and operational monitoring/kill-switches.

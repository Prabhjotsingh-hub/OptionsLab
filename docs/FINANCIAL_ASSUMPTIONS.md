# OptionsLab — Financial Assumptions & Quantitative Conventions

This document defines the canonical financial precision rules, unit semantics, cash-flow sign conventions, temporal conventions, and scope boundaries enforced by OptionsLab starting in Phase 1.

---

## 1. Monetary Precision & Numerical Computation Boundary

### A. Domain Monetary Values (`Decimal`)
- All monetary quantities, prices, strikes, premiums, transaction costs, contract quantities, and multipliers in `core/models/` are stored and validated as exact `decimal.Decimal` objects.
- **Binary Floating-Point Rejection**: Domain validators explicitly reject raw Python `float` inputs (e.g., `150.5`) and `bool` values on `Decimal` fields. Callers must pass `Decimal("150.50")`, `int`, or an exact numeric string `"150.50"`.
- **Negative-Zero Normalization**: Zero inputs with a negative sign bit (e.g., `Decimal("-0.00")` or `"-0.00"`) are normalized via `copy_abs()` to unsigned zero (`Decimal("0.00")`) while preserving decimal scale.
- **Non-Finite Rejection**: `NaN`, `+Infinity`, and `-Infinity` are rejected across all domain numeric fields.

### B. Future Scientific Computation Boundary (`float64`)
- In future quantitative calculation phases, vectorized numerical engines (NumPy/SciPy for Black-Scholes, root-finding, and Monte Carlo simulation) will operate on 64-bit IEEE 754 floating-point arrays (`numpy.float64`).
- Conversion from `Decimal` domain inputs to `float64` will occur exclusively at the entry boundary of quantitative calculation services, and final outputs will be converted back into `Decimal` (`MetricValue`) when constructing `CalculationResult` payloads.

### C. Rounding Policy
- **Intermediate Calculations**: Never round intermediate mathematical calculations or stored domain properties (`premium_per_contract`, `total_entry_premium`, `signed_premium_cash_flow`, `net_initial_cash_flow`, `mid_price`, `spread`).
- **Presentation & Reporting**: Rounding for display (e.g., 2 decimal places for currency values, 4 decimal places for option Greeks) must occur strictly at the presentation or export boundary.

---

## 2. Explicit Financial Units & Cash-Flow Sign Conventions

| Concept | Domain Field / Property | Unit & Sign Definition | Constraint |
| :--- | :--- | :--- | :--- |
| **Underlying / Option Market Quote** | `MarketQuote.bid`, `ask`, `last_price` | Quoted in `currency` per 1 unit of underlying or per 1 option unit | Finite `Decimal >= 0` or `None` |
| **Strike Price** | `OptionContract.strike_price` | Exercise price in `currency` per 1 unit of the underlying asset | Finite `Decimal > 0` |
| **Contract Multiplier** | `OptionContract.multiplier` | Number of underlying units covered by 1 option contract | Finite `Decimal > 0` (Explicit; no silent 100 default) |
| **Position / Leg Quantity** | `OptionPosition.quantity`, `StrategyLeg.quantity` | Number of option contracts | Finite `Decimal > 0` (Direction is stored in `direction`) |
| **Direction Sign** | `.direction_sign` | `+1` for `LONG` exposure, `-1` for `SHORT` exposure | `int` (`1` or `-1`) |
| **Entry Premium (Per Unit)** | `OptionPosition.entry_premium`, `StrategyLeg.entry_premium` | Unsigned gross option premium in `currency` per 1 underlying unit (pre-multiplier) | Finite `Decimal >= 0` |
| **Premium Per Contract** | `.premium_per_contract` | Unsigned gross premium for 1 contract: `entry_premium * contract.multiplier` | Exact `Decimal >= 0` |
| **Total Gross Entry Premium** | `.total_entry_premium` | Unsigned gross premium across all contracts: `entry_premium * contract.multiplier * quantity` | Exact `Decimal >= 0` |
| **Signed Premium Cash Flow** | `.signed_premium_cash_flow` | Initial premium cash flow at entry: `-total_entry_premium` for `LONG` (cash outflow / debit paid); `+total_entry_premium` for `SHORT` (cash inflow / credit received) | Signed `Decimal` |
| **Transaction Cost** | `OptionPosition.transaction_cost`, `StrategyLeg.transaction_cost` | Total execution cost (commissions + fees) for the position or leg in `currency`, **always treated as a cash outflow** | Finite `Decimal >= 0` (defaults to `Decimal("0.00")`) |
| **Net Initial Cash Flow** | `.net_initial_cash_flow` | `signed_premium_cash_flow - transaction_cost` (for `LONG`: `-total_entry_premium - transaction_cost`; for `SHORT`: `+total_entry_premium - transaction_cost`) | Signed `Decimal` |

### Strategy-Level Cash-Flow Aggregates
On `Strategy`:
- `total_transaction_cost`: $\sum_{i} \text{leg}_i.\text{transaction\_cost}$ (`>= 0`).
- `net_premium_cash_flow`: $\sum_{i} \text{leg}_i.\text{signed\_premium\_cash\_flow}$ (sums leg-level signed premium cash flows directly without applying another direction sign).
- `net_initial_cash_flow`: $\sum_{i} \text{leg}_i.\text{net\_initial\_cash\_flow} = \text{net\_premium\_cash\_flow} - \text{total\_transaction\_cost}$.

---

## 3. Option Contract, Multiplier, and Strategy Conventions

1. **Explicit Exercise Style**: Every `OptionContract` requires an explicit `ExerciseStyle` (`EUROPEAN`, `AMERICAN`, or `BERMUDAN`). The domain layer never silently classifies contracts as European.
2. **Explicit Per-Contract Multiplier & Strategy Uniformity**:
   - `OptionContract.multiplier` has no default value and must be specified explicitly.
   - Within a `Strategy`, all legs must share the same `underlying_asset_id` and `currency`, while each `StrategyLeg` uses its own `leg.contract.multiplier`.
   - Heterogeneous multipliers across legs (e.g., standard `100`-multiplier contracts combined with `10`-multiplier mini contracts on the same underlying, or calendar spreads across exchange lot-size changes) are supported and flagged via `Strategy.has_uniform_multiplier: bool`.
   - **Out-of-Scope Corporate Actions**: Complex corporate-action-adjusted deliverables (such as multi-asset spin-off baskets, cash-boot deliverables, or non-standard per-unit strike bases) are outside the current single-underlying domain model and are never silently assumed.
3. **Directional Representation**: Long and short exposures are represented exclusively by `PositionDirection.LONG` and `PositionDirection.SHORT`. Negative contract quantities are strictly rejected.

---

## 4. Currency Conventions

- All currency fields (`UnderlyingAsset.currency`, `OptionContract.currency`, `OptionPosition.currency`, `MarketQuote.currency`) are normalized to uppercase and validated against recognized 3-letter ISO 4217 currency codes.
- **Cross-Entity Currency Consistency**:
  - `OptionPosition.currency` must match `OptionPosition.contract.currency` (enforced via `CurrencyMismatchError`).
  - All `StrategyLeg` contracts within a `Strategy` must share the exact same currency (enforced via `CurrencyMismatchError`).

---

## 5. Time, Date, and Expiration Conventions

1. **Contract Expiration Date (`datetime.date`)**:
   - `OptionContract.expiration_date` is stored strictly as a calendar `date` (`YYYY-MM-DD`).
   - Passing a `datetime` object or timestamp string to `expiration_date` is rejected so timestamps are never silently truncated into dates.
2. **Event and Market Timestamps (`datetime.datetime` in UTC)**:
   - `OptionPosition.created_at`, `Strategy.created_at`, `MarketQuote.quote_timestamp`, and `CalculationResult.calculated_at` require timezone-aware `datetime` objects.
   - Naive `datetime` instances and date-only values are rejected, and all valid timestamps are normalized to `datetime.UTC`.

---

## 6. Market Data Integrity Rules

- Observed market quotes (`MarketQuote`) are strictly distinct from theoretical model valuations (`CalculationResult`).
- Missing market prices (`bid`, `ask`, `last_price`) or sizes (`bid_size`, `ask_size`) are represented as `None` and are **never** fabricated as `0`.
- When `quality_status == DataQualityStatus.VALID`, at least one price (`bid`, `ask`, or `last_price`) must be non-null (enforced via `QuoteConsistencyError`).
- `bid_size` cannot be specified when `bid is None`, and `ask_size` cannot be specified when `ask is None` (enforced via `QuoteConsistencyError`).
- When both `bid` and `ask` are present, crossed markets (`bid > ask`) are rejected with `QuoteConsistencyError`.
- `MarketQuote.mid_price` and `MarketQuote.spread` are computed only when both `bid` and `ask` are present (`not None`); otherwise they return `None`.

---

## 7. Explicitly Unsupported Financial Functionality in Phase 1

Phase 1 provides the validated domain and engineering foundation only. The following are **not** implemented in Phase 1:
- Expiry payoff and break-even calculations.
- Multi-leg strategy payoff aggregation.
- Black-Scholes pricing, binomial trees, or Monte Carlo simulation.
- Analytical or numerical option Greeks.
- Implied or historical volatility calculation.
- Portfolio risk metrics (VaR, Expected Shortfall, stress testing).

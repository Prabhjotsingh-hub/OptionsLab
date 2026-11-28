# ADR-003: Monetary Precision and Numerical Computation Boundary

## Status
Accepted (Phase 1)

## Context
Financial systems must handle exact monetary specifications (strike prices, entry premiums, contract multipliers, transaction costs, market quotes) without introducing binary floating-point representation errors (e.g., `0.1 + 0.2 != 0.3`), while also supporting high-performance scientific calculations (Black-Scholes, SciPy root-finding, NumPy Monte Carlo) in later phases.

## Decision
1. **Domain Layer (`Decimal`)**: All monetary amounts, prices, quantities, and multipliers in `core/models/` use Python's `decimal.Decimal`.
2. **Strict Float Rejection**: `core.validators.coerce_strict_decimal` accepts `Decimal`, `int`, or numeric `str`, and explicitly rejects raw `float` values as well as `NaN` and `Infinity`.
3. **Explicit Scientific Boundary**: Future quantitative engines (NumPy/SciPy) will convert validated `Decimal` domain inputs to `float64` explicitly at the mathematical solver boundary and convert final metrics back to `Decimal` when constructing `MetricValue` items inside `CalculationResult`.
4. **No Intermediate Rounding**: Computed domain properties (`premium_per_contract`, `total_entry_premium`, `mid_price`, `spread`) never round intermediate results.

## Alternatives Considered
1. **Use `float` everywhere**: Simplifies NumPy interoperability, but causes representation artifacts in strikes, premiums, and cash accounting (`Decimal(0.1)` issues and inexact equality checks).
2. **Use `Decimal` for all scientific computing (including Black-Scholes and Monte Carlo)**: Incompatible with vectorized `numpy` / `scipy.stats` operations and orders of magnitude slower for numerical integration and root-finding.
3. **Fixed-point integer cents/pips**: Fragile across multi-currency options and fractional tick sizes (e.g., FX options quoted to 4–5 decimal places or index multipliers).

## Reasoning
Separating exact `Decimal` domain representation from future `float64` scientific computation gives OptionsLab both accounting-grade accuracy in domain records and full access to SciPy/NumPy numerical algorithms when pricing engines are introduced.

## Consequences
- Callers constructing domain models must supply `Decimal`, `int`, or numeric strings rather than binary `float` literals.
- Arithmetic properties on positions and quotes (`total_entry_premium`, `mid_price`, `spread`) are exact and deterministic.

## Known Trade-offs
- Requires explicit `float(decimal_value)` and `Decimal(str(float_value))` conversion adapters when bridging to NumPy/SciPy in future phases.

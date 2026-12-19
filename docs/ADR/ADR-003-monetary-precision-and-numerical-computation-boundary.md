# ADR-003: Monetary Precision and Numerical Computation Boundary

## Status
Accepted (Phase 1); Amended (Phase 8 / Stage 8.6 — Recording Pure-`Decimal` Quantitative Execution Across Phases 4–8)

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

---

## Amendment (Phases 4–8 / Stage 8.6): Pure-`Decimal` Quantitative Engine Boundary

### Context for Amendment
Phase 1 (`Status: Accepted`) anticipated converting validated `Decimal` domain inputs to IEEE-754 `float64` when implementing future Black-Scholes pricing, implied volatility root-finding, numerical integration, and Monte Carlo simulation via `NumPy`/`SciPy`. During Phase 4 through Phase 8 implementation, OptionsLab instead realized every analytical pricing, Greeks, volatility, strategy payoff, deterministic scenario, VaR/Expected Shortfall, and single-underlying Monte Carlo engine strictly within pure Python 3.12 standard-library `Decimal` and exact rational (`Fraction`) arithmetic.

### Amended Decision
1. **No `float` / `NumPy` / `SciPy` / `Pandas` in `core/` (Phases 1–8)**: The entire `core/` domain and quantitative engine layer (`core/payoff.py`, `core/strategy_payoff.py`, `core/price_grid.py`, `core/pricing.py`, `core/greeks.py`, `core/volatility.py`, `core/scenario.py`, `core/risk.py`, and `core/models/*`) operates strictly with `decimal.Decimal` (plus exact `fractions.Fraction` for piece-wise payoff break-even/bound analysis and `random.Random.getrandbits(64)` dyadic rationals `(2b + 1) / 2^65` for seeded Monte Carlo simulation). Binary `float` conversions (`float(...)`, `random.Random.random()`) are prohibited inside `core/`.
2. **Isolated Working Contexts & Output Rounding**: Internal quantitative engines execute inside isolated `decimal.localcontext()` scopes (typically `prec = 28` to `2_200` depending on mathematical stability requirements, `ROUND_HALF_EVEN`, trapping `InvalidOperation`, `DivisionByZero`, and `Overflow`), never mutating the caller's global thread context, and round final public `Decimal` outputs once to 28 significant digits (`ROUND_HALF_EVEN`).
3. **Static & Runtime Enforcement**: Architectural tests (`test_domain_layer_has_zero_forbidden_dependencies` and AST checks in `tests/unit/test_risk_monte_carlo.py` / `tests/integration/test_phase8_market_data_integration.py`) enforce zero forbidden external scientific/UI/infrastructure imports and zero `float` calls across `core/`.
4. **Future Vectorized Backend Boundary (Phase 9+)**: Should future multi-asset correlated portfolio analytics or high-volume GPU/vectorized workloads explicitly require `NumPy`/`SciPy` `float64` acceleration, such code must reside behind an explicit opt-in boundary adapter (preserving Phase 1–8 `core/` pure-`Decimal` contracts unmodified).

### Consequences & Trade-offs of the Pure-`Decimal` Core
- Eliminates IEEE-754 representation drift, tail-CDF catastrophic cancellation, and floating-point platform variance across BSM pricing, analytical Greeks, IV inversion, quadratic Delta-Gamma solving, and seeded Monte Carlo sampling.
- Trades raw throughput for arbitrary-precision determinism: pure-`Decimal` simulation is bounded explicitly by pre-execution compute caps (`MAX_MC_EXPIRY_PATHS = 50_000`, `MAX_MC_HORIZON_PATHS = 20_000`, `MAX_MC_TIME_STEPS = 1_000`, `MAX_MC_COMPUTE_OPS = 2_000_000`), while preserving sub-second latency for analytical pricing, Greeks, Historical VaR, Parametric VaR, and deterministic scenario grids.

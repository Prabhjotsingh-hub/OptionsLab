# OptionsLab — Domain Model Specification

## 1. Domain Model Overview

The OptionsLab domain layer (`core/models/`) is built on deeply immutable (`frozen=True`, `extra="forbid"`, `tuple` sequences, and `MappingProxyType` metadata) Pydantic v2 models that enforce structural and financial invariants at construction time.

```mermaid
classDiagram
    class UnderlyingAsset {
        +str asset_id
        +str symbol
        +str display_name
        +AssetCategory category
        +str currency
        +str? exchange
    }

    class OptionContract {
        +str contract_id
        +str underlying_asset_id
        +OptionType option_type
        +Decimal strike_price
        +date expiration_date
        +ExerciseStyle exercise_style
        +Decimal multiplier
        +str currency
        +SettlementType? settlement_type
        +Mapping~str,str~ metadata
    }

    class OptionPosition {
        +str position_id
        +OptionContract contract
        +PositionDirection direction
        +Decimal quantity
        +Decimal entry_premium
        +Decimal transaction_cost
        +str currency
        +datetime created_at
        +direction_sign() int
        +premium_per_contract() Decimal
        +total_entry_premium() Decimal
        +signed_premium_cash_flow() Decimal
        +net_initial_cash_flow() Decimal
    }

    class PayoffPoint {
        +Decimal expiry_price
        +Decimal intrinsic_value_per_unit
        +Decimal gross_payoff
        +Decimal expiry_payoff
        +Decimal net_pnl
        +Moneyness moneyness
    }

    class BreakEvenResult {
        +BreakEvenStatus status
        +Decimal? break_even_price
        +Decimal? lower_bound
        +Decimal? upper_bound
        +bool upper_unbounded
        +str? reason
    }

    class PayoffBound {
        +BoundStatus status
        +Decimal? net_pnl
        +is_unlimited() bool
    }

    class PositionPayoffReport {
        +str position_id
        +str contract_id
        +OptionType option_type
        +PositionDirection direction
        +str currency
        +Decimal net_initial_cash_flow
        +BreakEvenResult break_even
        +PayoffBound max_profit
        +PayoffBound max_loss
        +tuple~PayoffPoint~ series
        +has_unlimited_profit() bool
        +has_unlimited_loss() bool
    }

    OptionContract ..> UnderlyingAsset : references underlying_asset_id
    OptionPosition *-- OptionContract : holds contract
    PositionPayoffReport *-- BreakEvenResult : break_even
    PositionPayoffReport *-- PayoffBound : max_profit / max_loss
    PositionPayoffReport *-- "0..*" PayoffPoint : series
```

---

## 2. Exception Hierarchy (`core/exceptions.py`)

- `OptionsLabError(Exception)`
  - `DomainError(OptionsLabError)`
    - `DomainValidationError(DomainError, ValueError)`: Dual inheritance allows direct callers of `core.validators` and `core.payoff` to catch `DomainValidationError` while Pydantic v2 validators aggregate raised errors into `pydantic.ValidationError`.
      - `CurrencyMismatchError(DomainValidationError)`
      - `StrategyConsistencyError(DomainValidationError)`
      - `QuoteConsistencyError(DomainValidationError)`
      - `UnsupportedContractError(DomainValidationError, PayoffCalculationError)`
    - `PayoffCalculationError(DomainError)`
    - `PricingCalculationError(DomainError)`: Raised when theoretical pricing encounters numerical overflow or domain failure.
  - `ConfigurationError(OptionsLabError)`
  - `MarketDataError(OptionsLabError)`: Base exception for provider, normalization, and market-data retrieval failures (`ProviderAuthenticationError`, `ProviderRateLimitError`, `ProviderTimeoutError`, `ProviderUnavailableError`, `SymbolNotFoundError`, `ProviderDataNormalizationError`).

---

## 3. Core Entities (`core/models/`)

### 3.1 `UnderlyingAsset` (`core/models/asset.py`)
- `asset_id: str`, `symbol: str`, `display_name: str`, `category: AssetCategory`, `currency: str`, `exchange: str | None`.

### 3.2 `OptionContract` (`core/models/option.py`)
- `contract_id: str`, `underlying_asset_id: str`, `option_type: OptionType`, `strike_price: Decimal` (`> 0`), `expiration_date: date`, `exercise_style: ExerciseStyle`, `multiplier: Decimal` (`> 0`), `currency: str`, `settlement_type: SettlementType | None`, `metadata: Mapping[str, str]` (immutable `MappingProxyType`).

### 3.3 `OptionPosition` (`core/models/position.py`)
- `position_id: str`, `contract: OptionContract`, `direction: PositionDirection`, `quantity: Decimal` (`> 0`), `entry_premium: Decimal` (`>= 0`, per unit), `transaction_cost: Decimal` (`>= 0`, total), `currency: str` (must match `contract.currency`), `created_at: datetime` (UTC).
- Computed properties: `direction_sign`, `premium_per_contract`, `total_entry_premium`, `signed_premium_cash_flow`, and `net_initial_cash_flow`.

### 3.4 `StrategyLeg` & `Strategy` (`core/models/strategy.py`)
- `StrategyLeg`: Single leg with `contract`, `direction`, `quantity`, `entry_premium`, `transaction_cost`, and cash-flow properties.
- `Strategy`: Multi-leg container enforcing non-empty legs, identical `underlying_asset_id`, and identical `currency` across legs, with `has_uniform_multiplier`, `total_transaction_cost`, `net_premium_cash_flow`, and `net_initial_cash_flow` properties.

### 3.5 `MarketQuote` (`core/models/market.py`)
- Observed quote snapshot enforcing `bid <= ask`, non-orphaned `bid_size`/`ask_size`, and at least one non-null price when `quality_status == DataQualityStatus.VALID`.

### 3.6 `CalculationResult` (`core/models/result.py`)
- Reproducibility envelope enforcing `SUCCESS`, `WARNING`, and `FAILED` payload/warning/error invariants.

---

## 4. Phase 2 Payoff Models (`core/models/payoff.py`)

### 4.1 `PayoffPoint`
Immutable evaluation of an `OptionPosition` at a single expiration spot price `expiry_price` ($S_T \ge 0$):
- `expiry_price: Decimal` ($\ge 0$)
- `intrinsic_value_per_unit: Decimal` ($\ge 0$)
- `gross_payoff: Decimal` ($\ge 0$, `intrinsic_value_per_unit * quantity * multiplier`)
- `expiry_payoff: Decimal` (`+gross_payoff` for `LONG`, `-gross_payoff` for `SHORT`)
- `net_pnl: Decimal` (`expiry_payoff + net_initial_cash_flow`)
- `moneyness: Moneyness` (`ITM`, `ATM`, or `OTM`)
- **Cross-Field Invariants**:
  1. `abs(expiry_payoff) == gross_payoff`.
  2. `intrinsic_value_per_unit == 0` $\iff$ `gross_payoff == 0` and `moneyness in {ATM, OTM}`.
  3. `intrinsic_value_per_unit > 0` $\iff$ `gross_payoff > 0` and `moneyness == ITM`.
  4. `expiry_price == 0` $\implies$ `moneyness != ATM` (since `strike_price > 0`).
  *(Design Note: `PayoffPoint` intentionally omits redundant `strike_price` and `option_type` fields on every grid point; position-level direction, option type, and cash-flow consistency across `series` are enforced by `PositionPayoffReport`).*

### 4.2 `BreakEvenResult`
Explicit representation of break-even analysis over $S_T \in [0, \infty)$:
- `status: BreakEvenStatus` (`UNIQUE`, `RANGE`, or `UNREACHABLE`)
- `break_even_price: Decimal | None` (required $\ge 0$ when `UNIQUE`; must be `None` when `RANGE` or `UNREACHABLE`)
- `lower_bound: Decimal | None` (required $\ge 0$ when `RANGE`; must be `None` otherwise)
- `upper_bound: Decimal | None` (required $\ge \text{lower\_bound}$ when `RANGE` and `upper_unbounded=False`; must be `None` otherwise)
- `upper_unbounded: bool` (`True` for $[K, \infty)$ put ranges; `False` otherwise)
- `reason: str | None` (required when `UNREACHABLE`, optional when `RANGE`, `None` when `UNIQUE`)

### 4.3 `PayoffBound`
Explicit representation of maximum profit ($\sup_{S_T \ge 0} \text{net\_pnl}(S_T)$) or maximum loss ($\inf_{S_T \ge 0} \text{net\_pnl}(S_T)$):
- `status: BoundStatus` (`FINITE` or `UNLIMITED`)
- `net_pnl: Decimal | None` (single authoritative signed net P&L extremum when `FINITE`; must be `None` when `UNLIMITED`)
- `is_unlimited: bool` property.

### 4.4 `PositionPayoffReport`
Complete summary returned by `analyze_position_payoff`:
- `position_id: str`, `contract_id: str`, `option_type: OptionType`, `direction: PositionDirection`, `currency: str`, `net_initial_cash_flow: Decimal`
- `break_even: BreakEvenResult`
- `max_profit: PayoffBound`
- `max_loss: PayoffBound`
- `series: tuple[PayoffPoint, ...]`
- `has_unlimited_profit: bool` and `has_unlimited_loss: bool` properties.
- **Cross-Field Invariants**:
  1. `LONG CALL` must have `UNLIMITED` `max_profit` and `FINITE` `max_loss`.
  2. `SHORT CALL` must have `FINITE` `max_profit` and `UNLIMITED` `max_loss`.
  3. `LONG PUT` and `SHORT PUT` must have `FINITE` `max_profit` and `FINITE` `max_loss`.
  4. When both bounds are `FINITE`, `max_loss.net_pnl <= max_profit.net_pnl`.
  5. Every point in `series` must satisfy direction sign consistency on `expiry_payoff` and `net_pnl == expiry_payoff + net_initial_cash_flow`.

---

## 5. Phase 3 Strategy Payoff Models (`core/models/strategy_payoff.py`)

### 5.1 `LegPayoffPoint` & `StrategyPayoffPoint`
- `LegPayoffPoint`: Per-leg public `Decimal` evaluation (`leg_index >= 0`, `contract_id`, `expiry_price >= 0`, `expiry_payoff`, `net_pnl`) following Phase 2 conventions.
- `StrategyPayoffPoint`: Aggregated strategy evaluation (`expiry_price >= 0`, `expiry_payoff`, `net_pnl`, `leg_payoffs: tuple[LegPayoffPoint, ...]`). When `leg_payoffs` is populated, validators enforce sequential `leg_index` (`0..n-1`), matching `expiry_price`, and deterministic left-to-right `Decimal` summation (`expiry_payoff == sum(lp.expiry_payoff)` and `net_pnl == sum(lp.net_pnl)`) inside `calculation_decimal_context()`.

### 5.2 `StrategyBreakEvenSegment` & `StrategyBreakEvenResult`
- `StrategyBreakEvenSegment`: Connected break-even component (`BreakEvenStructureKind.POINT` or `INTERVAL`, bounded `[lower_bound, upper_bound]` or unbounded `[lower_bound, infinity)` with `upper_unbounded=True`, plus `is_exact: bool`).
- `StrategyBreakEvenResult`: Complete break-even root structure (`StrategyBreakEvenStatus`: `NONE`, `SINGLE_POINT`, `MULTIPLE_POINTS`, `INTERVAL`) enforcing strict ascending disjointness across `segments`.

### 5.3 `StrategyPayoffReport`
Immutable summary of a multi-leg strategy's expiry payoff analysis:
- Analytical summary fields (`net_premium_cash_flow`, `total_transaction_cost`, `net_initial_cash_flow`, `asymptotic_upside_slope`, `break_even`, `max_profit`, `max_loss`) represent independent 28-digit `ROUND_HALF_EVEN` conversions from exact `Fraction` totals, while `series` stores deterministic Phase 2 per-leg public `Decimal` sums.
- **Cross-Field Invariants**:
  1. `asymptotic_upside_slope` sign (`> 0`, `< 0`, `== 0`) matches `UNLIMITED` vs. `FINITE` states on `max_profit` and `max_loss`.
  2. When both `max_profit` and `max_loss` are `FINITE`, `max_loss.net_pnl <= max_profit.net_pnl`.
  3. Intermediate Value Theorem consistency: `break_even.status == NONE` iff `max_profit.net_pnl < 0` or `max_loss.net_pnl > 0`.
  4. `series` points have strictly ascending `expiry_price` without duplicates, and any populated `pt.leg_payoffs` has length `leg_count`.
  *(Independently rounded cash-flow totals and public `Decimal` series points are intentionally not forced to satisfy exact arithmetic identities or lie inside exact rational extrema bounds on extreme-precision inputs.)*

### 5.4 `ExactStrategyCashFlows` (`core/strategy_payoff.py`)
Frozen dataclass exposing the exact `Fraction` cash-flow decomposition derived from validated leg inputs (`leg_premium_cash_flows`, `leg_transaction_costs`, `leg_net_initial_cash_flows`, `net_premium_cash_flow`, `total_transaction_cost`, `net_initial_cash_flow`) prior to 28-digit `Decimal` conversion.

### 5.5 `CriticalPricePoint` & `PriceGrid` (`core/models/price_grid.py`)
- `CriticalPricePoint`: Immutable metadata for a critical coordinate inside a `PriceGrid` (`price >= 0`, `is_strike`, `is_break_even`, `is_zero_bound`, `is_exact`). Enforces at least one classification flag and `price == 0` when `is_zero_bound=True`.
- `PriceGrid`: Immutable underlying-price scenario container (`mode: GridGenerationMode`, `min_price`, `max_price`, `base_point_count`, `prices: tuple[Decimal, ...]`, `critical_points: tuple[CriticalPricePoint, ...]`) enforcing strict ascending ordering, zero duplicates, endpoint equality, equal-bounds single-point rules, `MAX_BASE_GRID_POINTS = 10_000` / `MAX_TOTAL_GRID_POINTS = 10_500`, and critical-point membership in `prices`.

---

## 6. Phase 4 Black-Scholes-Merton Pricing Models (`core/models/pricing.py`)

### 6.1 `BsmInputs`
Immutable input bundle for European non-dividend-paying BSM pricing:
- `option_type: OptionType` (`CALL` or `PUT`)
- `spot_price: Decimal` ($> 0$), `strike_price: Decimal` ($> 0$)
- `time_to_expiration: Decimal` ($\ge 0$), `risk_free_rate: Decimal` (finite, positive/zero/negative), `volatility: Decimal` ($\ge 0$).

### 6.2 `BsmD1D2`
Immutable standard normal exponent and CDF decomposition when $T > 0$ and $\sigma > 0$ (rejected via `DomainValidationError` by `calculate_d1_d2` at $T = 0$ or $\sigma = 0$):
- `d1: Decimal`, `d2: Decimal` (`d2 <= d1`)
- `n_d1`, `n_d2`, `n_neg_d1`, `n_neg_d2` (all constrained to $[0, 1]$).

### 6.3 `BsmPricingResult`
Complete per-unit BSM valuation snapshot:
- Echoed inputs (`option_type`, `spot_price`, `strike_price`, `time_to_expiration`, `risk_free_rate`, `volatility`) plus `theoretical_price` ($\ge 0$), `intrinsic_value` ($\ge 0$), signed `time_value` (finite `Decimal`, may be negative), `discount_factor` ($> 0$), `discounted_strike` ($> 0$), and optional `d1`/`d2` (`Decimal | None`).
- **Zero-Volatility Limit ($\sigma = 0, T > 0$)**: Does not run the positive-volatility log-normal BSM probability formula; instead prices via the deterministic discounted-forward payoff ($\max(S - K e^{-rT}, 0)$ for calls and $\max(K e^{-rT} - S, 0)$ for puts) with `discount_factor = exp(-rT)`, `discounted_strike = K * exp(-rT)`, `d1 = None`, `d2 = None`, and potentially non-zero signed `time_value`.
- **Cross-Field Invariants**:
  1. **At Expiration ($T = 0$)**: `d1` and `d2` must both be `None`, `discount_factor == 1`, `discounted_strike == strike_price`, `theoretical_price == intrinsic_value`, and `time_value == 0`.
  2. **Zero Volatility ($\sigma = 0, T > 0$)**: `d1` and `d2` must both be `None` (no positive-volatility `d1`/`d2` ratio exists when $\sigma = 0$), `discounted_strike` is consistent with `strike_price * discount_factor`, and `theoretical_price` is consistent with the deterministic discounted-forward payoff ($\max(S - K_{\text{disc}}, 0)$ for calls, $\max(K_{\text{disc}} - S, 0)$ for puts) within the analytical 50-to-28-digit `ROUND_HALF_EVEN` half-ULP bounds in `_invariant_validation_context`.
  3. **Positive Time & Volatility ($T > 0, \sigma > 0$)**: `d1` and `d2` must both be populated (`not None`), enforcing `d2 <= d1`.
  4. **Time-Value Rounding Consistency**: `|(theoretical_price - intrinsic_value) - time_value|` is bounded in `_invariant_validation_context` by the analytical 50-to-28-digit `ROUND_HALF_EVEN` half-ULP sum across `theoretical_price`, `intrinsic_value`, and `time_value`.

### 6.4 `PutCallParityResult`
Diagnostic report checking $C - P = S - K e^{-rT}$:
- Stores `call_price` ($\ge 0$), `put_price` ($\ge 0$), `spot_price` ($> 0$), `strike_price` ($> 0$), `time_to_expiration` ($\ge 0$), `risk_free_rate` (finite), `discount_factor` ($> 0$), `discounted_strike` ($> 0$), `call_minus_put`, `forward_intrinsic_parity`, `residual`, `absolute_residual` ($\ge 0$), `tolerance` ($\ge 0$), and `is_satisfied: bool`.
- **Cross-Field Invariants**:
  1. `|(call_minus_put - forward_intrinsic_parity) - residual|` is bounded in `_invariant_validation_context` by the analytical 50-to-28-digit `ROUND_HALF_EVEN` half-ULP sum across `call_minus_put`, `forward_intrinsic_parity`, and `residual`.
  2. `absolute_residual == abs(residual)` (`residual.copy_abs()`).
  3. `is_satisfied == (absolute_residual <= tolerance)`.

---

## 7. Phase 5.1 Analytical Greeks Domain Models (`core/models/greeks.py`)

### 7.1 `BsmGreeksResult`
Immutable per-unit analytical BSM Greeks snapshot on the strictly interior domain ($S > 0, K > 0, T > 0, \sigma > 0$, finite $r$):
- Echoed inputs (`option_type`, `spot_price`, `strike_price`, `time_to_expiration`, `risk_free_rate`, `volatility`) plus `delta`, `gamma` ($\ge 0$), signed `theta` (per `1.00` year), `vega` ($\ge 0$, per `1.00` $\sigma$), signed `rho` (per `1.00` $r$), `d1`, and `d2`.
- Read-only scaled convenience properties (`BsmGreeksResult` and `PositionGreeksResult`), evaluated inside a pinned 28-digit `ROUND_HALF_EVEN` context with public exponent range `Emin = -999,999`, `Emax = 999,999` (subnormal quantization floor `Etiny = -1,000,026`, normalizing exact zero and subnormal-underflowing zero to unsigned `Decimal("0.00")`):
  - `theta_per_calendar_day`: `theta / 365` (ACT/365 calendar-day scaling convention).
  - `vega_per_one_pct`: `vega / 100` (per `+1` percentage-point volatility move).
  - `rho_per_one_pct`: `rho / 100` (per `+1` percentage-point interest-rate move).
  - Accessing any of these convenience properties traps `Overflow` and `InvalidOperation` and raises `PricingCalculationError` if the scaled value exceeds the supported public Decimal exponent range.
- **Cross-Field Invariants** (verified in bounded wide-exponent `_invariant_validation_context`, `Emin = MIN_EMIN`, `Emax = MAX_EMAX`, `prec` in `[170, 1,050]` for validated `Decimal` inputs with at most `MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS = 1,000` significand digits; inputs exceeding `1,000` digits are rejected deterministically with `DomainValidationError` rather than truncated; finite-result checks forbid `Infinity <= Infinity`):
  1. For `OptionType.CALL`: `0 <= delta <= 1` and `rho >= 0`. For `OptionType.PUT`: `-1 <= delta <= 0` and `rho <= 0`.
  2. `d2 <= d1`, and `|(d1 - d2) - volatility * sqrt(time_to_expiration)|` is within exact input-vs-output rounding bounds.
  3. **Gamma–Vega Identity**: `|((gamma * spot_price * volatility * time_to_expiration) * spot_price) - vega|` is bounded by the analytical 50/100-to-28-digit half-ULP propagation bound.

### 7.2 `PositionGreeksResult`
Immutable single-position Greeks model scaled linearly from a validated `OptionPosition` and `unit_greeks: BsmGreeksResult`:
- Stores `position_id`, `contract_id`, `option_type`, `direction`, `quantity` ($> 0$), `multiplier` ($> 0$), `currency`, `signed_exposure_units`, `unit_greeks`, and signed position-level `delta`, `gamma`, `theta`, `vega`, `rho` plus scaled convenience properties (`theta_per_calendar_day` under ACT/365, `vega_per_one_pct`, `rho_per_one_pct`, sharing the same 28-digit `Emin = -999,999` / `Emax = 999,999` public range and `PricingCalculationError` overflow behavior).
- **Cross-Field Invariants**:
  1. `option_type == unit_greeks.option_type`.
  2. `signed_exposure_units` enforces `LONG > 0` and `SHORT < 0` strictly (independent of all rounding tolerances; zero exposure is never valid) and equals `direction_sign * quantity * multiplier` within rounding bounds (multiplier applied once; `entry_premium` and `transaction_cost` excluded).
  3. Each position Greek (`delta`, `gamma`, `theta`, `vega`, `rho`) matches `(direction_sign * quantity * multiplier) * unit_greeks.<greek>` within analytical multiplicative half-ULP bounds.

---

## 8. Phase 6.1 Volatility Analytics Domain Models (`core/models/volatility.py`)

### 8.1 `PriceObservation`, `HistoricalVolatilityResult` & Rolling HV Models
- `PriceObservation`: Immutable `(observed_at: datetime, price: Decimal)` with UTC-normalized timestamps and strictly positive finite prices (`> 0`).
- `HistoricalVolatilityResult`: Stores `observation_count >= 3`, `return_count == observation_count - 1 >= 2`, `annualization_factor > 0`, `observation_spacing_verified: bool`, `observation_interval_seconds` (required `> 0` iff `observation_spacing_verified=True`, `None` otherwise), `mean_log_return`, `sample_variance >= 0`, `periodic_volatility >= 0`, `annualized_volatility >= 0`, and `log_returns: tuple[Decimal, ...]` (`len == return_count`).
- `RollingHistoricalVolatilityPoint` & `RollingHistoricalVolatilityResult`: Enforces `window_size >= 2`, strictly increasing `window_end_index >= window_size`, and exact equal `timedelta` spacing across `observed_at` when `observation_spacing_verified=True` (and `observed_at=None` when `False`).

### 8.2 `ImpliedVolatilityConfig`, `ImpliedVolatilityResult` & `OptionQuoteInput`
- `ImpliedVolatilityConfig`: Immutable solver parameters (`vol_tolerance=1e-12`, `price_abs_tolerance=1e-14`, `price_rel_tolerance=1e-12`, `min_volatility=1e-12`, `max_volatility=100`, `max_iterations=100`), enforcing `min_volatility < max_volatility` and at least one strictly positive price tolerance.
- `ImpliedVolatilityResult`: Enforces `converged == True`, `lower_bound < upper_bound`, `lower_bound <= market_price < upper_bound`, exact lower-bound consistency (`is_exact_lower_bound=True` $\iff$ `market_price == lower_bound`, `implied_volatility == 0`, `iterations == 0`, `residual == 0`), and 28-digit half-ULP residual consistency (`theoretical_price_at_iv - market_price == residual`).
- `OptionQuoteInput`: Strictly separates `MarketQuote` observations from `explicit_price` scalar observations (`validate_european_contract`, currency matching via `CurrencyMismatchError`, required `bid`/`ask`/`last_price` checks via `QuoteConsistencyError`, and `QuotePriceSource.EXPLICIT` vs quote-source exclusivity).

### 8.3 `VolatilitySmilePoint`, `VolatilitySmile`, `VolatilitySkewResult` & `VolatilitySurface`
- `VolatilitySmilePoint`: Stores `strike_price`, `option_type`, `market_price`, `price_source: QuotePriceSource`, `quote_timestamp`, `quality_status: DataQualityStatus`, `implied_volatility`, `moneyness` (`spot_price / strike_price`), and `log_moneyness` (`ln(spot_price / strike_price)`). Enforces `QuotePriceSource.EXPLICIT` $\implies$ `quote_timestamp=None` and `quality_status=VALID`, while `MarketQuote`-derived sources (`MID`, `BID`, `ASK`, `LAST`) require non-null UTC `quote_timestamp`.
- `VolatilitySmile`: Enforces uniform `option_type` across all `points`, strictly increasing unique strikes, ACT/365F maturity window consistency (`valuation_timestamp.date() <= expiration_date` and $T \in [T_{\min}, T_{\max}]$ within 28-digit half-ULP slack), rejection of non-`VALID` quotes when `allow_stale_quotes=False`, no future `quote_timestamp > valuation_timestamp`, and `moneyness == spot_price / strike_price` within 28-digit rounding bounds.
- `VolatilitySkewResult`: Captures `low_strike < high_strike`, `low_strike_iv`, `high_strike_iv`, optional coupled (`atm_strike`, `atm_iv`, `butterfly_spread`), `strike_skew`, and `log_moneyness_slope`, enforcing 28-digit half-ULP consistency for `strike_skew == low_strike_iv - high_strike_iv` and `butterfly_spread == 0.5 * (low_strike_iv + high_strike_iv) - atm_iv`.
- `VolatilitySurface`: Enforces uniform `underlying_asset_id`, `option_type`, `currency`, `spot_price`, and `valuation_timestamp` across all `smiles`, strictly increasing `expiration_date` and `time_to_expiration`, and zero duplicate `(expiration_date, strike_price)` coordinates (no silent interpolation or extrapolation).
- **Model Relationships**: `OptionQuoteInput` items pair `OptionContract` with `MarketQuote` or `explicit_price`; `build_volatility_smile()` converts homogeneous `OptionQuoteInput` items into a `VolatilitySmile` holding `tuple[VolatilitySmilePoint, ...]`; `calculate_volatility_skew()` consumes a `VolatilitySmile` to produce a `VolatilitySkewResult`; and `build_volatility_surface()` composes homogeneous, chronologically ordered `VolatilitySmile` slices into a `VolatilitySurface`.

---

## 9. Phase 7.1 Market Data Domain Models (`core/models/market_data.py`)

Stage 7.1 establishes pure, provider-independent Pydantic v2 market-data contracts (`frozen=True`, `extra="forbid"`, strict `Decimal` and UTC timestamps) inside `core/`, strictly separating:
1. **Observed market prices**: `MarketQuote`, `OHLCVBar`, `UnderlyingQuote`, and `OptionChainEntry.quote` (missing sides remain `None`, never fabricated as zero).
2. **Provider-reported analytics**: `OptionChainEntry` fields prefixed `provider_*` (`provider_implied_volatility`, `provider_delta`, `provider_gamma`, `provider_theta`, `provider_vega`, `provider_rho`).
3. **OptionsLab-calculated analytics**: Phase 4 `BsmPricingResult`, Phase 5 `BsmGreeksResult`, and Phase 6 `ImpliedVolatilityResult` / `VolatilitySmile` / `VolatilitySkewResult` / `VolatilitySurface`.

*(Provider adapters, HTTP clients, rate-limiters, and caching infrastructure are deferred to Stages 7.2–7.4 outside `core/`.)*

### 9.1 Market Data Enumerations (`core/enums.py`)
- `BarInterval`: `1m`, `5m`, `15m`, `1h`, `1d`, `1wk`, `1mo`.
- `TradingSessionStatus`: `REGULAR`, `PRE_MARKET`, `POST_MARKET`, `CLOSED`, `HALTED`, `UNKNOWN`.
- `DataLatencyClass`: `REAL_TIME`, `DELAYED`, `END_OF_DAY`, `HISTORICAL`.

### 9.2 `ProviderCapabilities` & `ProviderHealthStatus`
- `ProviderCapabilities`: Declares `provider_id`, `display_name`, non-empty duplicate-free `supported_asset_categories`, capability flags (`supports_historical_ohlcv`, `supports_underlying_quotes`, `supports_option_chains`, `supports_real_time`, `provides_delayed_quotes`, `requires_api_key`), `typical_delay_seconds`, duplicate-free `supported_intervals` (required non-empty when `supports_historical_ohlcv=True`), and `max_requests_per_minute` (`>= 1`). Enforces `typical_delay_seconds > 0` consistency with `provides_delayed_quotes`.
- `ProviderHealthStatus`: Stores `provider_id`, strict bool `is_healthy`, UTC `checked_at`, optional non-negative `latency_ms`, and optional `message`.

### 9.3 `OHLCVBar` & `HistoricalOHLCVSeries`
- `OHLCVBar`: Stores `instrument_id`, UTC `bar_timestamp`, `interval: BarInterval`, strictly positive `open`/`high`/`low`/`close`, optional strictly positive `adjusted_close`, non-negative `volume`, ISO 4217 `currency`, `source`, and `quality_status: DataQualityStatus`. Enforces `low <= min(open, close)`, `high >= max(open, close)`, and `low <= high`.
- `HistoricalOHLCVSeries`: Stores `asset: UnderlyingAsset`, `interval`, non-empty `bars`, `source`, `latency_class: DataLatencyClass`, and UTC `retrieved_at`. Enforces uniform `instrument_id`, `currency`, and `interval` matching `asset`, strictly increasing unique `bar_timestamp` values, and `bar_timestamp <= retrieved_at`.
- `to_price_observations(use_adjusted_close: bool = False) -> tuple[PriceObservation, ...]`: Converts bars into Phase 6 `PriceObservation` tuples; uses `adjusted_close` only when explicitly requested and rejects missing `adjusted_close` rather than silently falling back to `close`.

### 9.4 `UnderlyingQuote`
- Combines `asset: UnderlyingAsset`, `quote: MarketQuote`, `session_status: TradingSessionStatus`, `latency_class: DataLatencyClass`, optional `delay_seconds`, optional positive `previous_close`, optional non-negative `volume`, and UTC `retrieved_at`.
- Enforces `quote.instrument_id == asset.asset_id`, `quote.currency == asset.currency`, `quote.quote_timestamp <= retrieved_at`, `delay_seconds > 0` when `latency_class == DELAYED`, and forbids `delay_seconds > 0` when `latency_class == REAL_TIME`.

### 9.5 `OptionChainEntry` & `OptionChainSnapshot`
- `OptionChainEntry`: Pairs `contract: OptionContract` (preserving explicit `multiplier > 0` and true `exercise_style`) with `quote: MarketQuote`, optional non-negative `volume` / `open_interest`, and optional `provider_*` analytics (`provider_implied_volatility`, `provider_delta`, `provider_gamma`, `provider_theta`, `provider_vega`, `provider_rho`). Enforces `quote.instrument_id == contract.contract_id` and `quote.currency == contract.currency`.
- `OptionChainSnapshot`: Bundles `underlying: UnderlyingAsset`, `underlying_quote: UnderlyingQuote`, UTC `valuation_timestamp` and `retrieved_at` (`valuation_timestamp <= retrieved_at`), non-empty `entries`, `source`, `latency_class`, and `session_status`. Enforces `underlying_quote.asset == underlying`, uniform `underlying_asset_id` and `currency`, rejects duplicate `(option_type, expiration_date, strike_price)` coordinates, and deterministically sorts `entries` ascending by `(expiration_date, option_type.value, strike_price)` without mutating caller input.
- `expirations() -> tuple[date, ...]`: Returns unique expiration dates in ascending order.
- `to_quote_inputs(expiration_date: date, option_type: OptionType, price_source: QuotePriceSource | None = None) -> tuple[OptionQuoteInput, ...]`: Extracts a single-expiry, single-option-type slice into Phase 6 `OptionQuoteInput` instances (rejecting `QuotePriceSource.EXPLICIT` and preserving `AMERICAN`/`BERMUDAN` contracts so `OptionQuoteInput` rejects unsupported non-European contracts rather than silently relabeling them).

---

## 10. Phase 8 Risk & Scenario Domain Models (`core/models/risk.py`, `core/models/scenario.py`)

- **Stage 8.2 Risk & Strategy Greeks Models (`core/models/risk.py`)**:
  - `LegMarketContext`: Binds explicit non-fabricated `(time_to_expiration, risk_free_rate, volatility, data_quality, source)` to a contract (`<= MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS = 1_000` digits).
  - `RiskHorizon`: Separates `TRADING_252` / `ACT_365` volatility scaling (`volatility_years`) from explicit `ACT/365` calendar theta carry (`calendar_years`), preventing silent trading-day vs. calendar-day mixing.
  - `RiskCalculationMetadata` & `RiskResultMetadata`: Validate methodology-specific pairings (`HISTORICAL_SIMULATION`, `PARAMETRIC_*`, `MONTE_CARLO`, `ANALYTICAL_GREEKS`), strict `0 < confidence_level < 1`, status invariants (`SUCCESS` / `WARNING` / `FAILED`), and estimation flags.
  - `LegGreeksContribution` & `StrategyGreeksSummary`: Store per-unit `BsmGreeksResult`, signed leg exposure (`direction_sign * quantity * multiplier`), scaled leg Greeks, and deterministic strategy aggregates (`net_delta`, `net_gamma`, `net_theta`, `net_vega`, `net_rho`) with half-ULP invariant checks inside `_invariant_validation_context`.
- **Stage 8.3 Deterministic Scenario Models (`core/models/scenario.py`)**:
  - `ScenarioShockSpec` & `ScenarioGridSpec`: Explicit factor modes (`ShockMode.ABSOLUTE`/`RELATIVE`, `RateShockUnit.BASIS_POINTS`/`DECIMAL`, ACT/365 `horizon_calendar_days`), rejecting duplicate axis values, empty axes, invalid relative bounds, and Cartesian grids exceeding `MAX_SCENARIO_GRID_POINTS = 10_000` before allocation.
  - `ShockedMarketAssumptions`, `TaylorPnlAttributionResult`, `LegScenarioValuation`, `ScenarioEvaluationResult`, & `ScenarioGridResult`: Frozen Pydantic models verifying shocked state bounds (`shocked_spot > 0`, `volatilities >= 0`, `times_shocked <= times_baseline`), sequential leg indices, Taylor component sum invariants, forward MTM vs. inception P&L consistency, and min/max scenario identification.
- **Stage 8.4 Empirical, Historical & Parametric VaR / Expected Shortfall Models (`core/models/risk.py`)**:
  - `HistoricalPriceSeriesInput` & `HistoricalReturnSeriesInput`: Explicit disambiguated series wrappers (`equally_spaced_confirmed=True`, positive chronological prices or finite single-period log returns, capped at `MAX_HISTORICAL_LOSS_OBSERVATIONS = 25_000`).
  - `HistoricalVarConfig` & `ParametricVarConfig`: Validated VaR/ES engine configurations enforcing `0 < confidence_level < 1`, bounded `bar_horizon_steps`, explicit `MultiPeriodReturnMode` (`NON_OVERLAPPING` default vs. `ROLLING_OVERLAPPING`), positive physical `underlying_volatility`, and explicit signed `underlying_drift`.
  - `EmpiricalVarEsResult` & `VarEsResult`: Immutable outputs enforcing coherent `expected_shortfall_loss >= var_loss` (with half-ULP tolerance), negative tail gains preserved without zero clamping, and strict methodology separation (`historical_losses` & `quantile_method` for `HISTORICAL_SIMULATION`; `probability_measure=PHYSICAL` & `baseline_greeks` for `PARAMETRIC_DELTA_NORMAL` / `PARAMETRIC_DELTA_GAMMA`).
- **Stage 8.5 Monte Carlo Simulation Models (`core/models/risk.py`)**:
  - `MonteCarloConfig`: Frozen configuration enforcing probability-measure separation (`RISK_NEUTRAL` without horizon vs. `PHYSICAL` with explicit `RiskHorizon`, `annualized_drift`, and `underlying_volatility`), strict boolean `antithetic` / `include_spot_path_steps` flags, non-negative integer `seed`, bounded time steps (`<= MAX_MC_TIME_STEPS = 1_000`), and compute limits (`MAX_MC_EXPIRY_PATHS = 50_000`, `MAX_MC_HORIZON_PATHS = 20_000`, `MAX_MC_COMPUTE_OPS = 2_000_000`).
  - `MonteCarloValuationResult`: Risk-neutral diagnostic pricing output storing estimated contract and per-unit price, sample standard deviation, standard error, confidence/pair metadata, and `standard_error >= 0` invariants (without storing large path arrays).
  - `MonteCarloRiskResult`: Physical-measure forward MTM simulation output storing strictly ascending `confidence_levels` (`<= MAX_MC_CONFIDENCE_LEVELS = 50`), paired coherent `VarEsResult` summaries, settled/active leg counts across multi-expiry event steps (`event_times_calendar_years`), and simulation reproducibility metadata.
- **Stage 8.6 Integration & Top-Level Export Closure (`core/__init__.py`, `market_data/service.py`)**:
  - All Phase 8 enums (`MultiPeriodReturnMode` alongside Stages 8.2–8.3 enums), models, resource-limit constants, and calculation functions are re-exported directly from top-level `core`.
  - `market_data.ChainScenarioAnalysisResult` provides an immutable integration report pairing observed spot/quote resolution, matched `OptionChainEntry` records (keeping `provider_*` metadata distinct), Phase 6 `ImpliedVolatilityResult` objects, resolved `LegMarketContext` inputs, `StrategyGreeksSummary`, and Stage 8.3 `ScenarioEvaluationResult` / `ScenarioGridResult` outputs.

---

## 11. Phase 9.2 Portfolio Domain Models (`core/models/portfolio.py`)

Stage 9.2 establishes the pure-`Decimal`, deeply immutable portfolio domain contracts (`ConfigDict(frozen=True, extra="forbid")`, `MappingProxyType` metadata, `Decimal` significand bounded at `MAX_PORTFOLIO_SIGNIFICAND_DIGITS = 1_000`) while preserving `OptionPosition` and `Strategy` unmodified. Portfolio calculation engines (covariance factorization, valuation, VaR/ES, attribution, and stress engines) remain deferred to Stages 9.3–9.6.

- **Ownership, Bijection & Lifecycle Wrappers**:
  - `PortfolioPosition`: Wraps an existing `OptionPosition` with `portfolio_position_id`, `portfolio_id`, optional `parent_strategy_id`, `PortfolioPositionStatus` (`OPEN`, `CLOSING`, `EXPIRED`, `EXERCISED`, `ASSIGNED`, `CLOSED`), `opened_at`, and optional `closed_at` (`closed_at` disallowed on active holdings; required `>= opened_at` on inactive holdings).
  - `PortfolioStrategy`: Wraps an existing single-underlying `Strategy` and enforces strict 1-to-1 ordered bijection against `member_positions` (`contract`, `direction`, `quantity`, `entry_premium`, `transaction_cost`, `portfolio_id`, `parent_strategy_id`), forbidding partial-unwind drift inside `OPEN` strategies without an updated immutable revision.
  - `Portfolio`: Root aggregate combining `UnderlyingAsset` registry, `standalone_positions` (`parent_strategy_id is None`), `strategies`, and `cash_balances` under strict disjointness (`portfolio_position_id`, `OptionPosition.position_id`, `portfolio_strategy_id`, and `Strategy.strategy_id` globally non-overlapping), `contract.currency == asset.currency` (disallowing quanto contracts), cash double-count isolation (`account_bucket` collision forbidden), and resource limits (`MAX_PORTFOLIO_ASSETS = 50`, `MAX_PORTFOLIO_STRATEGIES = 250`, `MAX_PORTFOLIO_POSITIONS = 1_000`, `MAX_PORTFOLIO_CURRENCIES = 20`).
- **Cash, FX & Downstream Structural Output Contracts**:
  - `PortfolioCashBalance`: Explicit signed `Decimal` cash or margin debit balance per `(currency, account_bucket)` without modifying forward MTM option cash flows.
  - `FxRateQuote`: Positive strict-`Decimal` spot FX quote (`<base_currency>/<quote_currency>`) requiring `rate == 1` on self-pairs and enforcing `quote_currency == portfolio.base_currency` inside `PortfolioValuation` (never defaulting missing FX rates to `1`).
  - `PortfolioAssetExposure`, `PortfolioCurrencyExposure`, `PortfolioValuation`, `PortfolioRiskContribution`, `PortfolioRiskSummary`, `PortfolioScenarioResult`, & `PortfolioRiskReport`: Immutable structural contracts enforcing currency-level and asset-level equity/P&L sum parity, zero FX sensitivity on base currency, coherent `ES >= VaR` bounds (`MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS = 2_000`), exact `local + FX + cross == portfolio_mtm_pnl_base` scenario decomposition, `has_statistical_probability=False` on deterministic/hypothetical stress results, and mandatory model limitation records.

---

## 12. Phase 9.3 Risk-Factor, Alignment & Covariance Models (`core/models/covariance.py`)

Stage 9.3 establishes the immutable pure-`Decimal` contracts and computational limits for multi-asset risk-factor histories, alignment diagnostics, empirical/EWMA covariance matrices, and PSD matrix factorizations (`MAX_RISK_FACTORS = 100`, `MAX_SPECTRAL_DIAG_FACTORS = 60`, `MAX_ALIGNED_OBSERVATIONS = 25_000`, `MAX_JACOBI_SWEEPS = 100`, `MAX_COVARIANCE_SIGNIFICAND_DIGITS = 1_000`):

- **Risk-Factor Identity & Histories**:
  - `RiskFactorKey`: Canonical identifier over `(factor_type, target_id, quote_currency, tenor_bucket)` with deterministic `sort_key`, validating `FX_LOG_RETURN` non-self currency pairs, forbidding `tenor_bucket` on spot/FX log returns and `quote_currency` on IV/rate changes.
  - `RiskFactorObservation` & `RiskFactorObservationSeries`: Strictly UTC-ordered level histories enforcing positive levels for `SPOT_LOG_RETURN`/`FX_LOG_RETURN`, non-negative levels for `IMPLIED_VOL_CHANGE`, valid IANA `trading_timezone` metadata, and non-duplicate timestamps.
- **Alignment & Matrix Contracts**:
  - `AlignmentDiagnostics` & `AlignedFactorReturns`: Synchronized factor return/change matrix indexed in canonical `RiskFactorKey` order over strictly increasing UTC period boundaries with explicit discarded-observation accounting and alignment flags (`CROSS_TIMEZONE_ALIGNMENT`, `STALE_INPUT_ALLOWED`).
  - `CovarianceConfig`, `CovarianceDiagnostics`, & `CovarianceMatrixSpec`: Validated `SAMPLE_UNBIASED` / `SAMPLE_MLE` / `EWMA` (`0 < ewma_lambda < 1`, default `0.94`, `min_observations >= 2` default `60`) configuration and symmetric $K \times K$ pure-`Decimal` covariance/correlation matrices rejecting missing correlations for positive-variance pairs and fabricated numerical correlations for zero-variance factors.
  - `CholeskyFactorResult` & `JacobiEigenResult`: Immutable factorization outputs encoding $K \times r$ Complete-Pivoted Cholesky factors ($B B^T = \Sigma$), permutation pivots, and optional $K \le 60$ Symmetric Jacobi descending eigenvalues, sign-normalized eigenvectors, effective rank, condition number, and public reconstruction/orthogonality error bounds.

---

## 13. Phase 9.4 Portfolio Valuation & Multi-Asset Scenario Models (`core/models/portfolio_valuation.py`)

Stage 9.4 adds pure-`Decimal` portfolio market snapshots, position/strategy valuation records, lifecycle audit containers, and deterministic multi-asset/FX scenario contracts (`MAX_PORTFOLIO_SCENARIO_POINTS = 1_000`, `MAX_PORTFOLIO_SCENARIO_REVAL_OPS = 50_000`):

- **Market Snapshots & Mark Distinction**:
  - `PortfolioAssetMarketInput` & `PortfolioMarketSnapshot`: Require explicit positive spot inputs (`Decimal` or `UnderlyingQuote`), `LegMarketContext`, `FxRateQuote`, optional observed `MarketQuote`s (`use_observed_option_quotes`, `OptionMarkBasis`), optional `settlement_spot_prices` for inactive payoff inspection, timestamp checks (`<= valuation_timestamp`), and explicit quality/staleness gates (`allow_stale_inputs`, `max_quote_age_seconds`).
  - `PositionValuationDetail`, `StrategyValuationDetail`, `InactiveHoldingRecord`, & `PortfolioValuationResult`: Pair canonical `PortfolioValuation` with position-level distinction across `unit_theoretical_value`, `unit_expiry_intrinsic_value`, `unit_current_mark`, signed market/theoretical/expiry values, initial cash flows (`gross`, `transaction_cost`, `net`), unrealized P&L, local Greeks, and non-`OPEN` historical exclusions (`included_in_active_mtm = False`).
- **Deterministic Multi-Factor Scenario Contracts**:
  - `AssetScenarioShock`, `CurrencyRateScenarioShock`, `FxScenarioShock`, & `PortfolioScenarioSpec`: Bound asset spot/IV shifts, per-currency rate shifts, non-base FX shifts, and `liquidity_slippage_penalty_base`, enforcing `has_statistical_probability = False` and separating `PortfolioValuationMethod.FULL_REVALUATION` from `APPROXIMATE_TAYLOR`.
  - `PortfolioScenarioPositionOutcome`, `PortfolioScenarioStrategyOutcome`, `PortfolioScenarioAssetOutcome`, `PortfolioScenarioCurrencyOutcome`, & `PortfolioScenarioEvaluation`: Enforce hierarchical aggregation parity against `PortfolioScenarioResult` including exact `local + FX + cross == total_pnl_base` across option and cash holdings.

---

## 14. Phase 9.5 Portfolio VaR, Expected Shortfall & Attribution Models (`core/models/portfolio_risk.py`)

Stage 9.5 defines the validated pure-`Decimal` configuration, sensitivity, reconciliation, and result models backing portfolio risk estimation (`MAX_PORTFOLIO_MC_PATHS = 10_000`, `MAX_PORTFOLIO_MC_OP_BUDGET = 2_000_000`, `MAX_PORTFOLIO_MC_REVAL_OPS = 200_000`, `MAX_PORTFOLIO_MC_TIME_STEPS = 1_000`, `MAX_PORTFOLIO_HISTORICAL_REVAL_OPS = 500_000`, `MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS = 500`):

- **Attribution & Risk Method Configs**:
  - `PortfolioAttributionConfig`: Selects component granularities (`ASSET`, `STRATEGY`, `POSITION`, `CURRENCY`, `RISK_FACTOR`), standalone VaR/ES, component VaR/ES, leave-one-out incremental VaR/ES, and Euler marginal risk without duplicate kinds or orphaned marginal flags.
  - `PortfolioHistoricalVarConfig`: Configures historical horizon/bars, `NON_OVERLAPPING` vs `ROLLING_OVERLAPPING` sampling, `EMPIRICAL_LOWER` vs `LINEAR_TYPE_7` estimators, cash FX inclusion toggle, and rejects unsupported `RISK_FACTOR` attribution.
  - `PortfolioParametricVarConfig`: Configures confidence level, interior `RiskHorizon`, explicit `covariance_is_annualized` / `bars_per_year` scaling discipline, cash FX toggle, and attribution.
  - `PortfolioFactorDriftOverride` & `PortfolioMonteCarloConfig`: Enforce `ProbabilityMeasure.PHYSICAL` (rejecting `RISK_NEUTRAL`), explicit integer `seed`, `num_paths >= 100` (even for `antithetic=True`), explicit annualization scaling, and uniqueness across factor drift overrides.
- **Diagnostics & Canonical Run Output**:
  - `PortfolioFactorSensitivity`, `PartitionAllocationResidual`, & `PortfolioRiskRunResult`: Pair the canonical Phase 9.2 `PortfolioRiskSummary` with exact theoretical baseline value, annualized/calendar horizon consistency, sample/MC diagnostics (`mc_standard_error_base`, `mc_event_times_years`, `mc_factor_rank`), per-factor sensitivity derivatives, and per-partition Euler allocation residuals.

---

## 15. Phase 9.6 Portfolio Stress Testing & Reverse Search Models (`core/models/portfolio_stress.py`)

Stage 9.6 establishes immutable pure-`Decimal` stress-scenario, crisis-replay, hierarchical attribution, batch comparison, 1D sensitivity, and reverse-stress domain contracts (`MAX_STRESS_SCENARIOS_PER_BATCH = 100`, `MAX_STRESS_SHOCKS_PER_SCENARIO = 250`, `MAX_STRESS_REVALUATIONS = 50_000`, `MAX_STRESS_SENSITIVITY_GRID_POINTS = 25`, `MAX_REVERSE_STRESS_ITERATIONS = 80`, `MAX_REVERSE_STRESS_SCAN_POINTS = 41`, `MAX_STRESS_COMPUTE_OPS = 100_000`):

- **Scenario Definition & Historical Metadata**:
  - `StressFactorShock`: Pairs a canonical `RiskFactorKey` with strict-`Decimal` `shock_value` (bounded within defensible finite log-return, implied-vol, and rate shock caps) and optional `contract_id` override (permitted strictly for `IMPLIED_VOL_CHANGE`).
  - `StressScenarioAssumptions` & `HistoricalCrisisMetadata`: Enforce `FULL_REVALUATION` primary evaluation, `horizon_calendar_days >= 0`, `liquidity_slippage_penalty_base >= 0`, `include_cash_in_fx_risk`, `allow_unused_factors`, auxiliary `allow_approximate_reference`, crisis window ordering (`crisis_end_date >= crisis_start_date`), data-quality status, and explicit `omitted_market_factors`.
  - `PortfolioStressScenario` & `StressScenarioSet`: Enforce `has_statistical_probability = False`, require `historical_metadata` cleanly for `StressScenarioCategory.HISTORICAL`, require `>= 2` shocks for `COMBINED`, forbid duplicate `(factor, contract_id)` keys, and prevent `scenario_id` duplicates inside bounded batches.
- **Reconciled Stress Outcomes, Batch Comparison & Reverse Search**:
  - `StressPositionOutcome`, `StressStrategyOutcome`, `StressAssetOutcome`, `StressCurrencyOutcome`, `StressPortfolioSummary`, `StressAttributionResult`, & `StressScenarioEvaluation`: Separate entry initial cash flow, current market value, baseline theoretical value, stressed value, unrealized P&L, liquidity slippage penalty, local/FX/cross P&L decomposition, cash FX impact, optional auxiliary Taylor reference, and linear vs. nonlinear convexity impact with exact residual accounting.
  - `StressComparisonEntry`, `StressComparisonResult`, `StressSensitivityPoint`, `StressSensitivityResult`, & `ReverseStressResult`: Rank worst-to-best stress scenarios across one shared baseline, sweep bounded 1D sensitivity curves, and report 1D-ray reverse stress status (`CONVERGED`, `BOUNDARY_REACHED`, `MULTIPLE_SOLUTIONS`, `FAILED_TO_CONVERGE`), discontinuity flags, alternate crossing intervals, and explicit scope limitations without claiming calibrated probabilities or global optimality.

---

## 16. Phase 9.7 Cross-Module Consolidation & Invariant Refinements

- **Propagated 28-Digit Rounding Tolerances (`core/models/portfolio.py`, `core/models/portfolio_valuation.py`)**: Multiplicative FX translation checks (`fx * local` and cross-term products) use `_product_math_tolerance` with 28-digit output rounding bounds inside isolated `_invariant_validation_context` precision so exact high-precision multi-currency totals never fail invariant checks due to 28-digit serialization rounding or caller Decimal traps.
- **Unified `SPOT_LOG_RETURN` Currency Qualification (`core/_portfolio_var_engines.py`, `core/_portfolio_stress.py`, `core/portfolio_risk.py`)**: Accepts both `market_data.alignment`-produced currency-qualified keys (`quote_currency=asset.currency`) and manually constructed unqualified spot keys (`quote_currency=None`) uniformly across Historical VaR, Delta-Normal VaR, Monte Carlo VaR, factor scenario bridges, and Stress testing, while rejecting mismatched `quote_currency` declarations (`CurrencyMismatchError`) and duplicate mixed qualifications (`RiskConsistencyError` / `PortfolioConsistencyError`).

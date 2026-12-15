# OptionsLab — Architecture Specification

## 1. Architectural Vision & System Boundaries

OptionsLab is structured around clean layered boundaries that decouple deterministic financial domain logic from user interfaces, runtime environment configuration, and future persistence or market data adapters.

```mermaid
flowchart TD
    subgraph Presentation["Presentation Layer (app/)"]
        UI["app/main.py (Streamlit Entry Point)"]
    end

    subgraph Configuration["Configuration & Infrastructure Layer (config/)"]
        CFG["config/settings.py (AppSettings)"]
        LOG["config/logging_config.py (Structured Logger)"]
    end

    subgraph Domain["Core Domain Layer (core/)"]
        GRID["core/price_grid.py (Strategy Price Grid & Series Engine)"]
        STRAT["core/strategy_payoff.py (Multi-Leg Strategy Payoff Engine)"]
        PRICE["core/pricing.py (Black-Scholes-Merton Pricing Engine)"]
        GREEK["core/greeks.py (Analytical BSM Greeks Engine)"]
        VOL["core/volatility.py (Historical, Implied, Smile, Skew & Surface Volatility Engine)"]
        PAY["core/payoff.py (Core Options Payoff Engine)"]
        MOD["core/models/* (Pydantic v2 Domain, Strategy, Grid, Pricing, Greeks & Volatility Models)"]
        VAL["core/validators.py (Deterministic Validators)"]
        ENUM["core/enums.py (Domain Enumerations)"]
        EXC["core/exceptions.py (Exception Hierarchy)"]
    end

    UI --> CFG
    UI --> LOG
    UI --> EXC
    CFG --> ENUM
    CFG --> EXC
    CFG --> VAL
    LOG --> ENUM
    LOG --> EXC
    GRID --> STRAT
    GRID --> PAY
    GRID --> MOD
    GRID --> VAL
    GRID --> ENUM
    GRID --> EXC
    STRAT --> PAY
    STRAT --> MOD
    STRAT --> VAL
    STRAT --> ENUM
    STRAT --> EXC
    PRICE --> PAY
    PRICE --> MOD
    PRICE --> VAL
    PRICE --> ENUM
    PRICE --> EXC
    GREEK --> PAY
    GREEK --> MOD
    GREEK --> VAL
    GREEK --> ENUM
    GREEK --> EXC
    VOL --> PRICE
    VOL --> GREEK
    VOL --> MOD
    VOL --> VAL
    VOL --> ENUM
    VOL --> EXC
    PAY --> MOD
    PAY --> VAL
    PAY --> ENUM
    PAY --> EXC
    MOD --> VAL
    MOD --> ENUM
    MOD --> EXC
    VAL --> EXC
```

---

## 2. Layered Responsibilities

### A. Domain Layer (`core/`)
- **Responsibility**: Defines the canonical financial vocabulary, data contracts, unit semantics, structural invariants, and pure deterministic quantitative payoff, strategy, grid, and theoretical pricing engines of OptionsLab.
- **Modules**:
  - `core/enums.py`: Domain enumerations (`AssetCategory`, `OptionType`, `ExerciseStyle`, `SettlementType`, `PositionDirection`, `Moneyness`, `BoundStatus`, `BreakEvenStatus`, `BreakEvenStructureKind`, `StrategyBreakEvenStatus`, `GridGenerationMode`, `DataQualityStatus`, `QuotePriceSource`, `CalculationType`, `CalculationStatus`, `Environment`, `LogLevel`).
  - `core/exceptions.py`: Typed exception hierarchy rooted at `OptionsLabError` and `DomainError` (`DomainValidationError`, `CurrencyMismatchError`, `StrategyConsistencyError`, `QuoteConsistencyError`, `PayoffCalculationError`, `UnsupportedContractError`, `PricingCalculationError`, `ConfigurationError`).
  - `core/validators.py`: Deterministic validation primitives for identifiers, trading symbols, ISO 4217 currency codes, strict `Decimal` coercion (rejecting binary `float`), immutable `MappingProxyType` metadata wrapping, calendar `date` enforcement, UTC timestamp normalization, and `calculation_decimal_context()`.
  - `core/models/asset.py`: `UnderlyingAsset` entity.
  - `core/models/option.py`: `OptionContract` entity.
  - `core/models/position.py`: `OptionPosition` entity with unit/contract/total gross premium and signed cash-flow properties.
  - `core/models/strategy.py`: `StrategyLeg` and `Strategy` entities with cross-leg consistency validation and cash-flow aggregates.
  - `core/models/market.py`: `MarketQuote` entity with non-fabricated optional price handling, price/size consistency rules, and `mid_price` / `spread` properties.
  - `core/models/result.py`: `CalculationResult` envelope and strongly typed metadata/payload structures.
  - `core/models/payoff.py`: `PayoffPoint`, `BreakEvenResult`, `PayoffBound`, and `PositionPayoffReport` value objects.
  - `core/models/strategy_payoff.py`: `LegPayoffPoint`, `StrategyPayoffPoint`, `StrategyBreakEvenSegment`, `StrategyBreakEvenResult`, and `StrategyPayoffReport` value objects.
  - `core/models/price_grid.py`: `CriticalPricePoint` and `PriceGrid` container with grid resource limits (`MIN_GRID_POINTS`, `MAX_BASE_GRID_POINTS`, `MAX_TOTAL_GRID_POINTS`).
  - `core/models/pricing.py`: Immutable BSM domain models (`BsmInputs`, `BsmD1D2`, `BsmPricingResult`, `PutCallParityResult`).
  - `core/models/greeks.py`: Immutable BSM per-unit and position-level analytical Greeks models (`BsmGreeksResult`, `PositionGreeksResult`) with signed exposure invariants and scaled read-only properties (Phase 5.1).
  - `core/models/volatility.py`: Immutable Phase 6 volatility models (`PriceObservation`, `HistoricalVolatilityResult`, `RollingHistoricalVolatilityPoint`, `RollingHistoricalVolatilityResult`, `ImpliedVolatilityConfig`, `ImpliedVolatilityResult`, `OptionQuoteInput`, `VolatilitySmilePoint`, `VolatilitySmile`, `VolatilitySkewResult`, `VolatilitySurface`).
  - `core/payoff.py`: Core Options Payoff Engine for individual European-style options (`calculate_intrinsic_value_per_unit`, `classify_expiry_moneyness`, `calculate_contract_expiry_payoff`, `calculate_position_payoff_at_price`, `generate_price_grid`, `calculate_payoff_series`, `calculate_payoff_range`, `calculate_break_even`, `calculate_max_profit`, `calculate_max_loss`, `analyze_position_payoff`).
  - `core/strategy_payoff.py`: Multi-Leg Strategy Payoff Engine (`ExactPublicBreakEvenCoordinate`, `ExactStrategyCashFlows`, `validate_strategy_for_expiry_payoff`, `calculate_exact_strategy_cash_flows`, `calculate_exact_strategy_pnl_at_price`, `calculate_exact_strategy_break_even_coordinates`, `calculate_strategy_expiry_payoff`, `calculate_strategy_payoff_at_price`, `calculate_strategy_break_even`, `calculate_strategy_max_profit`, `calculate_strategy_max_loss`, `analyze_strategy_payoff`).
  - `core/price_grid.py`: Deterministic Strategy Price Grid & Payoff Series Engine (`generate_uniform_price_grid`, `validate_explicit_price_sequence`, `compute_automatic_price_bounds`, `build_strategy_price_grid`, `calculate_strategy_payoff_series`, `calculate_strategy_payoff_range`).
  - `core/pricing.py`: Pure-`Decimal` Black-Scholes-Merton theoretical pricing engine (`standard_normal_cdf`, `calculate_discount_factor`, `calculate_d1_d2`, `calculate_bsm_price`, `calculate_bsm_call_price`, `calculate_bsm_put_price`, `calculate_bsm_contract_price`, `validate_put_call_parity`).
  - `core/greeks.py`: Pure-`Decimal` analytical BSM Greeks engine (`standard_normal_pdf`, `calculate_bsm_greeks`, `calculate_delta`, `calculate_gamma`, `calculate_theta`, `calculate_vega`, `calculate_rho`, `calculate_bsm_contract_greeks`, `calculate_position_greeks`).
  - `core/volatility.py`: Pure-`Decimal` Phase 6 volatility analytics engine (`calculate_log_returns`, `calculate_historical_volatility`, `calculate_historical_volatility_from_prices`, `calculate_historical_volatility_from_observations`, `calculate_rolling_historical_volatility`, `calculate_implied_volatility`, `build_volatility_smile`, `calculate_volatility_skew`, `build_volatility_surface`). Reuses `core/pricing.py` (`calculate_bsm_price`, `calculate_discount_factor`) and `core/greeks.py` (`calculate_vega`) inside isolated `Decimal` contexts without `float`, `Decimal.ln()`, `Decimal.exp()`, or external numerical libraries.
    - **Stage 6.3 Composition**: `build_volatility_smile` validates homogeneous `OptionQuoteInput` items, resolves quote prices/sources/ages, inverts per-strike IVs via `calculate_implied_volatility`, and emits `VolatilitySmile`; `calculate_volatility_skew` evaluates exact-strike wing skew, log-moneyness slope, and optional ATM butterfly on a `VolatilitySmile`; `build_volatility_surface` validates homogeneity across `VolatilitySmile` slices, sorts expiries ascending, verifies strictly increasing `time_to_expiration`, and emits `VolatilitySurface`.
  - **Public Package Export Boundary (`core/__init__.py`)**: Top-level `core` re-exports all domain enums (including `QuotePriceSource`), exceptions, all 11 volatility domain models (via `core/models/__init__.py`), and all 9 `core/volatility.py` public functions without circular imports.

### B. Configuration & Infrastructure Layer (`config/`)
- **Responsibility**: Manages environment variable loading, settings validation, secret isolation, and structured logging across the application.
- **Modules**:
  - `config/settings.py`: `AppSettings` (via `pydantic-settings`) and `load_settings()` factory translating validation errors into sanitized `ConfigurationError` instances.
  - `config/logging_config.py`: `StructuredLogFormatter`, `OptionsLabStreamHandler`, `configure_logging()`, `get_logger()`, and `redact_sensitive_text()`.

### C. Presentation Layer (`app/`)
- **Responsibility**: Renders user-facing Streamlit views and application health state by consuming validated configuration and domain contracts.
- **Modules**:
  - `app/main.py`: Minimal Streamlit application displaying system health status and sanitized environment metadata.

### D. Quality Layer (`tests/`)
- **Responsibility**: Enforces domain invariants, payoff engine mathematics, configuration failure modes, logging idempotency, credential redaction, architectural import boundaries, and headless UI startup.

---

## 3. Dependency Direction Rules

1. **`core/` is the innermost layer**:
   - `core/` depends only on the Python 3.12 standard library and `pydantic`.
   - `core/` **must never** import `streamlit`, `sqlalchemy`, `psycopg`, `config`, or `app`.
   - This rule is enforced automatically by `test_domain_layer_has_zero_forbidden_dependencies` in `tests/integration/test_foundation_integration.py`.
2. **`config/` depends inward on `core/`**:
   - `config/` reuses `core.enums`, `core.exceptions`, and `core.validators`.
   - `config/` never imports `app/` or `streamlit`.
3. **`app/` depends on `config/` and `core/`**:
   - `app/main.py` orchestrates startup initialization and UI rendering without duplicating validation rules.

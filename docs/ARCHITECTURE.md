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
        PAY["core/payoff.py (Core Options Payoff Engine)"]
        MOD["core/models/* (Pydantic v2 Domain & Payoff Entities)"]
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
    PAY --> MOD
    PAY --> VAL
    PAY --> ENUM
    PAY --> EXC
    MOD --> VAL
    MOD --> ENUM
    MOD --> EXC
```

---

## 2. Layered Responsibilities

### A. Domain Layer (`core/`)
- **Responsibility**: Defines the canonical financial vocabulary, data contracts, unit semantics, structural invariants, and pure deterministic quantitative payoff calculations of OptionsLab.
- **Modules**:
  - `core/enums.py`: Domain enumerations (`AssetCategory`, `OptionType`, `ExerciseStyle`, `SettlementType`, `PositionDirection`, `Moneyness`, `BoundStatus`, `BreakEvenStatus`, `DataQualityStatus`, `CalculationType`, `CalculationStatus`, `Environment`, `LogLevel`).
  - `core/exceptions.py`: Typed exception hierarchy rooted at `OptionsLabError` and `DomainError` (`DomainValidationError`, `CurrencyMismatchError`, `StrategyConsistencyError`, `QuoteConsistencyError`, `PayoffCalculationError`, `UnsupportedContractError`, `ConfigurationError`).
  - `core/validators.py`: Deterministic validation primitives for identifiers, trading symbols, ISO 4217 currency codes, strict `Decimal` coercion (rejecting binary `float`), immutable `MappingProxyType` metadata wrapping, calendar `date` enforcement, and UTC timestamp normalization.
  - `core/models/asset.py`: `UnderlyingAsset` entity.
  - `core/models/option.py`: `OptionContract` entity.
  - `core/models/position.py`: `OptionPosition` entity with unit/contract/total gross premium and signed cash-flow properties.
  - `core/models/strategy.py`: `StrategyLeg` and `Strategy` entities with cross-leg consistency validation and cash-flow aggregates.
  - `core/models/market.py`: `MarketQuote` entity with non-fabricated optional price handling, price/size consistency rules, and `mid_price` / `spread` properties.
  - `core/models/result.py`: `CalculationResult` envelope and strongly typed metadata/payload structures.
  - `core/models/payoff.py`: `PayoffPoint`, `BreakEvenResult`, `PayoffBound`, and `PositionPayoffReport` value objects.
  - `core/payoff.py`: Core Options Payoff Engine for individual European-style options (`calculate_intrinsic_value_per_unit`, `classify_expiry_moneyness`, `calculate_contract_expiry_payoff`, `calculate_position_payoff_at_price`, `generate_price_grid`, `calculate_payoff_series`, `calculate_payoff_range`, `calculate_break_even`, `calculate_max_profit`, `calculate_max_loss`, `analyze_position_payoff`).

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

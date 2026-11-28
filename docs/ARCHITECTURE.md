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
        MOD["core/models/* (Pydantic v2 Domain Entities)"]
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
    MOD --> VAL
    MOD --> ENUM
```

---

## 2. Layered Responsibilities

### A. Domain Layer (`core/`)
- **Responsibility**: Defines the canonical financial vocabulary, data contracts, unit semantics, and structural invariants of OptionsLab.
- **Modules**:
  - `core/enums.py`: Domain enumerations (`AssetCategory`, `OptionType`, `ExerciseStyle`, `SettlementType`, `PositionDirection`, `DataQualityStatus`, `CalculationType`, `CalculationStatus`, `Environment`, `LogLevel`).
  - `core/exceptions.py`: Typed exception hierarchy rooted at `OptionsLabError` and `DomainError`.
  - `core/validators.py`: Deterministic validation primitives for identifiers, trading symbols, ISO 4217 currency codes, strict `Decimal` coercion (rejecting binary `float`), calendar `date` enforcement, and UTC timestamp normalization.
  - `core/models/asset.py`: `UnderlyingAsset` entity.
  - `core/models/option.py`: `OptionContract` entity.
  - `core/models/position.py`: `OptionPosition` entity with unit/contract/total premium properties.
  - `core/models/strategy.py`: `StrategyLeg` and `Strategy` entities with cross-leg consistency validation.
  - `core/models/market.py`: `MarketQuote` entity with non-fabricated optional price handling and `mid_price` / `spread` properties.
  - `core/models/result.py`: `CalculationResult` envelope and strongly typed metadata/payload structures.

### B. Configuration & Infrastructure Layer (`config/`)
- **Responsibility**: Manages environment variable loading, settings validation, secret isolation, and structured logging across the application.
- **Modules**:
  - `config/settings.py`: `AppSettings` (via `pydantic-settings`) and `load_settings()` factory translating validation errors into `ConfigurationError`.
  - `config/logging_config.py`: `StructuredLogFormatter`, `OptionsLabStreamHandler`, `configure_logging()`, and `get_logger()`.

### C. Presentation Layer (`app/`)
- **Responsibility**: Renders user-facing Streamlit views and application health state by consuming validated configuration and domain contracts.
- **Modules**:
  - `app/main.py`: Minimal Phase 1 Streamlit application displaying system health status and sanitized environment metadata.

### D. Quality Layer (`tests/`)
- **Responsibility**: Enforces domain invariants, configuration failure modes, logging idempotency, credential redaction, architectural import boundaries, and headless UI startup.
- **Modules**:
  - `tests/conftest.py`: Shared deterministic domain fixtures.
  - `tests/unit/`: Isolated unit test modules for each domain model, configuration setting, and logging component.
  - `tests/integration/`: Cross-layer integration tests including AST-based dependency verification and Streamlit `AppTest` smoke tests.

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

---

## 4. Documented Architectural Deviations in Phase 1

In Section 4 of the Phase 1 specification, the target long-term directory diagram includes `services/`, `data/`, `excel/`, `reports/`, and `sample_data/`, subject to the rule:
> *"Every module must have a real responsibility. Do not create meaningless empty modules merely to match this diagram. Document any architectural deviations."*

Accordingly:
1. **Addition of `core/validators.py`**: Created to centralize ISO 4217 currency validation, strict `Decimal` conversion, identifier normalization, and UTC timestamp validation so business rules are not duplicated across the six model files in `core/models/`.
2. **Deferral of empty placeholder packages (`services/`, `data/`, `excel/`, `reports/`, `sample_data/`)**: Because Phase 1 strictly forbids pricing services, market data ingestion, database persistence, Excel exports, PDF reports, and sample datasets, these directories are omitted in Phase 1 rather than committing empty placeholder packages. They will be introduced in the exact phases where their concrete responsibilities are authorized.

---

## 5. Extension Strategy for Future Phases

- **Phase 2+ Quantitative Engines**: Pure mathematical engines (payoff analyzers, Black-Scholes pricers, Greek calculators, IV solvers) will be added under `core/` or `services/` accepting validated `core.models` instances and returning `CalculationResult` envelopes.
- **Data & Persistence (`data/`)**: Repository adapters and market data connectors will translate external payloads or SQLAlchemy rows into `UnderlyingAsset`, `OptionContract`, and `MarketQuote` domain objects at the infrastructure boundary.
- **Reporting (`excel/`, `reports/`)**: Export modules will consume immutable `CalculationResult` and `Strategy` objects without coupling reporting formats to the pricing formulas.

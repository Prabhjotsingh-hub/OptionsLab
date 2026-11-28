# ADR-001: Layered Modular Architecture

## Status
Accepted (Phase 1)

## Context
OptionsLab will grow across multiple phases from foundational domain modeling into Black-Scholes pricing, Greek analytics, implied volatility solvers, volatility surfaces, Monte Carlo risk engines, PostgreSQL persistence, and interactive Streamlit dashboards. A common failure mode in quantitative Streamlit applications is coupling financial domain definitions and mathematical formulas directly to UI session state (`st.session_state`), database ORM models, or environment variables.

## Decision
We adopt a strict layered modular architecture with explicit dependency direction:
1. **Domain Layer (`core/`)**: Pure domain enumerations, exceptions, validators, and immutable Pydantic v2 domain models (`core/models/`). Must have zero dependencies on UI (`streamlit`), persistence (`sqlalchemy`, `psycopg`), or application configuration (`config/`).
2. **Configuration & Infrastructure Layer (`config/`)**: Centralized `AppSettings` (`pydantic-settings`) and structured logging (`config/logging_config.py`). Depends inward on `core/`.
3. **Presentation Layer (`app/`)**: Streamlit entry point (`app/main.py`). Depends on `config/` and `core/`.
4. **Quality Layer (`tests/`)**: Unit and integration tests, including an AST-based architectural test (`test_domain_layer_has_zero_forbidden_dependencies`) that fails the build if any module in `core/` imports UI, database, or configuration packages.

Additionally, we defer creating empty placeholder packages (`services/`, `data/`, `excel/`, `reports/`, `sample_data/`) in Phase 1 so that every committed package in the repository has an active, tested responsibility.

## Alternatives Considered
1. **Single-package or flat Streamlit script architecture**: Fast to prototype, but impossible to reuse domain models in CLI scripts, background jobs, or APIs without importing Streamlit.
2. **Hexagonal / Ports-and-Adapters with abstract repository interfaces and DI containers in Phase 1**: Introduces speculative boilerplate (abstract factories, dependency injection containers, empty adapter folders) before any persistence or calculation use cases exist.

## Reasoning
Enforcing an inward-only dependency boundary keeps `core/` lightweight, deterministic, and independently importable from any Python context while avoiding speculative enterprise abstractions.

## Consequences
- All domain models and validators can be unit-tested in milliseconds without starting Streamlit or a database server.
- Future calculation services (`services/`), database adapters (`data/`), and export engines (`excel/`, `reports/`) can be added incrementally as consumers of `core/`.

## Known Trade-offs
- Deferred packages (`services/`, `data/`, `excel/`, `reports/`, `sample_data/`) are documented in `docs/ARCHITECTURE.md` rather than existing as empty directories in Phase 1.

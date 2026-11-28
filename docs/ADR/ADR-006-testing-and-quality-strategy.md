# ADR-006: Testing and Quality Strategy

## Status
Accepted (Phase 1)

## Context
Financial software requires high confidence in domain invariants, configuration safety, secret redaction, type safety, and architectural boundaries. Tests that merely assert hardcoded constants or skip runtime UI verification fail to catch real defects.

## Decision
1. **Pytest with Parametrized Boundary Testing**: Unit tests (`tests/unit/`) systematically verify both valid construction and invalid boundary rejection across all six domain model families, configuration overrides, and logging redaction.
2. **Architectural & Headless UI Integration Testing**: Integration tests (`tests/integration/test_foundation_integration.py`) use Python's `ast` module to verify that `core/` has zero forbidden imports (`streamlit`, `sqlalchemy`, `psycopg`, `config`, `app`), and use Streamlit's native `AppTest` testing framework to execute `app/main.py` headlessly in both healthy and misconfigured startup states.
3. **Strict Static Analysis Gate**:
   - **MyPy**: Configured in `pyproject.toml` with `strict = true` and `plugins = ["pydantic.mypy"]`.
   - **Ruff**: Configured for linting (`E`, `F`, `W`, `I`, `N`, `UP`, `B`, `A`, `C4`, `DTZ`, `T20`, `SIM`, `RET`, `ARG`, `PTH`, `ERA`, `RUF`) and formatting (`ruff format --check .`).

## Alternatives Considered
1. **Test `app/main.py` only by importing it or mocking `streamlit`**: Misses top-level script execution bugs and does not verify what elements Streamlit actually renders or whether secrets leak into rendered widgets.
2. **Permissive MyPy settings (`ignore_missing_imports = true`, `strict = false`)**: Allows untyped definitions and `Any` leakage across public interfaces.

## Reasoning
Combining parametrized unit tests, AST import boundary verification, headless `AppTest` execution, branch coverage (`pytest-cov`), Ruff (`DTZ` enabled), and strict MyPy provides automated verification for every Phase 1 acceptance gate.

## Consequences
- Every commit/phase must pass `pytest`, `pytest --cov=core`, `ruff check .`, `ruff format --check .`, and `mypy .` with zero errors.
- UI smoke tests run deterministically inside `pytest` without requiring an external browser session.

## Known Trade-offs
- Phase 1 intentionally omits `hypothesis` property-based testing dependencies because no numerical solvers or continuous payoff formulas exist yet; property-based tests will be evaluated in Phase 2+ when mathematical invariants (such as put-call parity and Greek bounds) are introduced.

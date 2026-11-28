# ADR-005: Dependency and Environment Management

## Status
Accepted (Phase 1)

## Context
OptionsLab targets a rich long-term stack (Pydantic, NumPy, SciPy, Pandas, Streamlit, Plotly, SQLAlchemy, PostgreSQL, Pytest, Ruff, MyPy), but Phase 1 is strictly scoped to the engineering foundation, domain models, configuration, logging, and minimal Streamlit health application. Installing unused libraries prematurely bloats the environment and obscures actual phase dependencies.

## Decision
1. **Phase-Aligned Direct Dependencies**: In Phase 1, `pyproject.toml` and `requirements.txt` declare only the dependencies actively required and verified in Phase 1:
   - Runtime: `pydantic>=2.10.0,<3.0.0`, `pydantic-settings>=2.7.0,<3.0.0`, `streamlit>=1.41.0,<2.0.0`
   - Development & Quality: `pytest>=8.3.0,<9.0.0`, `pytest-cov>=6.0.0,<7.0.0`, `ruff>=0.9.0,<1.0.0`, `mypy>=1.14.0,<2.0.0`
2. **Centralized Configuration (`pydantic-settings`)**: `AppSettings` loads `OPTIONSLAB_`-prefixed environment variables (and optional `.env` files), uses `SecretStr` for sensitive values (`db_password`), forbids `debug=True` in `production`, and provides `safe_display_summary()` for UI/log consumption.
3. **Preserve Existing Virtual Environment**: All packages are installed into the existing Windows Python 3.12.10 `.venv` without recreating `.venv` or installing globally.

## Alternatives Considered
1. **Pre-install the entire multi-phase dependency stack (`scipy`, `plotly`, `sqlalchemy`, `psycopg`) in Phase 1**: Violates Section 11 (*"Do not install all candidates blindly. Only install dependencies required by actual Phase 1 implementation and checks."*).
2. **Use raw `os.environ.get()` scattered across modules**: Lacks centralized schema validation, type coercion, and secret redaction.

## Reasoning
Keeping declared dependencies tightly synchronized with active code guarantees that every dependency in `pyproject.toml` and `requirements.txt` is exercised and verified by Phase 1 quality checks.

## Consequences
- Future phases will add `numpy`/`scipy` (pricing & volatility), `plotly` (interactive visualization), and `sqlalchemy`/`psycopg` (persistence) via explicit updates to `pyproject.toml` and `requirements.txt`.
- Database configuration fields exist on `AppSettings` to validate the configuration contract without requiring a running PostgreSQL server in Phase 1.

## Known Trade-offs
- Note that `streamlit` installs `numpy` and `pandas` as transitive dependencies in `.venv`, even though OptionsLab does not declare or import them directly until future quantitative phases are authorized.

# OptionsLab

**Advanced Options Analytics & Risk Intelligence Platform**

OptionsLab is an institutional-grade quantitative options analytics and risk intelligence platform engineered in Python 3.12. It is built incrementally with strict layered architecture, deterministic financial domain contracts, comprehensive automated testing, and static type verification.

---

## 1. Product Overview & Scope

OptionsLab is designed to support multi-phase quantitative derivative analytics:
- Validated financial domain modeling for underlyings, option contracts, directional positions, multi-leg strategies, market quotes, and reproducible calculation results.
- Environment-driven configuration with secret isolation and structured credential-redacting logging.
- Future phases will layer expiry payoff analysis, Black-Scholes-Merton theoretical pricing, analytical and numerical Greeks, implied volatility root-finding, volatility surface modeling, Monte Carlo simulation, Value at Risk (VaR) / Expected Shortfall (ES), stress testing, and institutional reporting.

---

## 2. Technology Stack

### Active in Phase 1 (Installed & Verified)
- **Language**: Python 3.12 (`3.12.10`)
- **Domain & Data Contracts**: Pydantic v2 (`pydantic`)
- **Configuration Management**: Pydantic Settings (`pydantic-settings`)
- **Presentation Layer**: Streamlit (`streamlit`)
- **Testing & Coverage**: Pytest (`pytest`, `pytest-cov`)
- **Linting & Formatting**: Ruff (`ruff`)
- **Static Type Checking**: MyPy (`mypy` with `pydantic.mypy` plugin in `--strict` mode)

### Planned for Subsequent Authorized Phases
- **Scientific & Numerical Computing**: `numpy`, `scipy`, `pandas` (Phases 2+)
- **Interactive Financial Visualization**: `plotly` (Phases 2+)
- **Persistence & Database Access**: `sqlalchemy`, `psycopg`, PostgreSQL
- **Containerization & CI/CD**: Docker, GitHub Actions

---

## 3. Architecture Summary

OptionsLab enforces strict inward dependency direction across four primary layers:

1. **Domain Layer (`core/`)**: Pure financial entities (`UnderlyingAsset`, `OptionContract`, `OptionPosition`, `StrategyLeg`, `Strategy`, `MarketQuote`, `CalculationResult`), domain enumerations (`core/enums.py`), domain exceptions (`core/exceptions.py`), and shared deterministic validators (`core/validators.py`). Has **zero** dependencies on Streamlit, databases, or environment state.
2. **Configuration & Infrastructure Layer (`config/`)**: Centralized `AppSettings` (`config/settings.py`) and reusable structured logging (`config/logging_config.py`) with UTC ISO-8601 timestamps, duplicate-handler prevention, and automatic credential redaction.
3. **Presentation Layer (`app/`)**: Minimal Streamlit system health entry point (`app/main.py`) consuming `config/` without embedding business logic or exposing sensitive configuration.
4. **Quality Layer (`tests/`)**: Isolated unit tests (`tests/unit/`) and cross-layer integration tests (`tests/integration/`), including AST-enforced dependency boundary verification and headless Streamlit `AppTest` smoke verification.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DOMAIN_MODEL.md](docs/DOMAIN_MODEL.md) for detailed specifications.

---

## 4. Local Setup & Installation (Windows / PowerShell)

Use the existing repository virtual environment (`.venv`):

```powershell
# 1. Verify Python version in the virtual environment
.\.venv\Scripts\python.exe --version

# 2. Install synchronized Phase 1 dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. (Optional) Create a local .env file from .env.example
Copy-Item .env.example .env
```

---

## 5. Running the Application

Start the minimal Streamlit health application from the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Or when `.venv` is activated in your PowerShell session:

```powershell
python -m streamlit run app/main.py
```

---

## 6. Testing & Quality Commands

Execute the verification suite from the workspace root:

```powershell
# Run full test suite
.\.venv\Scripts\python.exe -m pytest -v

# Run test suite with branch coverage on core/
.\.venv\Scripts\python.exe -m pytest --cov=core --cov-report=term-missing

# Run Ruff linter
.\.venv\Scripts\ruff.exe check .

# Verify code formatting
.\.venv\Scripts\ruff.exe format --check .

# Run strict MyPy static type analysis
.\.venv\Scripts\mypy.exe .
```

---

## 7. Current Implementation Status (Phase 1)

### Implemented and Verified in Phase 1
- Core domain exception hierarchy (`core/exceptions.py`) and enumerations (`core/enums.py`).
- Shared deterministic domain validators (`core/validators.py`).
- Immutable, validated Pydantic v2 domain models (`core/models/`):
  - `UnderlyingAsset`
  - `OptionContract`
  - `OptionPosition`
  - `StrategyLeg` and `Strategy`
  - `MarketQuote`
  - `CalculationResult` (`CalculationAssumptions`, `CalculationInputReference`, `CalculationWarning`, `CalculationErrorDetail`, `CalculationPayload`, `MetricValue`)
- Centralized environment-driven settings (`config/settings.py`) and `.env.example`.
- Structured UTC logging with secret redaction and idempotent handler initialization (`config/logging_config.py`).
- Minimal Streamlit foundation health view (`app/main.py`).
- Comprehensive unit and integration test suites (`tests/`).
- Architecture, setup, domain model, financial assumptions documentation, and ADRs (`docs/`).

### Explicitly Unimplemented Capabilities (Deferred to Future Phases)
In compliance with the strict Phase 1 boundary, the following capabilities are **not** implemented in Phase 1:
- Expiry payoff calculations and break-even detection.
- Combined multi-leg strategy payoff or risk aggregation.
- Black-Scholes-Merton theoretical option pricing.
- Analytical or numerical option Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$).
- Implied volatility numerical solvers and historical volatility estimators.
- Volatility surface interpolation and arbitrage checks.
- Live or historical external market data ingestion and database persistence.
- Portfolio-level aggregation, Monte Carlo simulation, VaR, Expected Shortfall, and stress testing.
- Interactive payoff/Greek charts and Excel/PDF export engines.

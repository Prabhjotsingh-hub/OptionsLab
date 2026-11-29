# OptionsLab

**Advanced Options Analytics & Risk Intelligence Platform**

OptionsLab is an institutional-grade quantitative options analytics and risk intelligence platform engineered in Python 3.12. It is built incrementally with strict layered architecture, deterministic financial domain contracts, comprehensive automated testing, and static type verification.

---

## 1. Product Overview & Scope

OptionsLab is designed to support multi-phase quantitative derivative analytics:
- Validated financial domain modeling for underlyings, option contracts, directional positions, multi-leg strategies, market quotes, and reproducible calculation results.
- Deterministic Core Options Payoff Engine for individual European-style option contracts and positions (expiry payoffs, net P&L with transaction costs, analytical break-even detection, maximum profit/loss bounds, unlimited exposure classification, and price-grid evaluation).
- Environment-driven configuration with secret isolation and structured credential-redacting logging.
- Future phases will layer multi-leg strategy payoff aggregation, Black-Scholes-Merton theoretical pricing, analytical and numerical Greeks, implied volatility root-finding, volatility surface modeling, Monte Carlo simulation, Value at Risk (VaR) / Expected Shortfall (ES), stress testing, and institutional reporting.

---

## 2. Technology Stack

### Active in Phases 1–2 (Installed & Verified)
- **Language**: Python 3.12 (`3.12.10`)
- **Domain & Data Contracts**: Pydantic v2 (`pydantic`)
- **Configuration Management**: Pydantic Settings (`pydantic-settings`)
- **Presentation Layer**: Streamlit (`streamlit`)
- **Testing & Coverage**: Pytest (`pytest`, `pytest-cov`)
- **Linting & Formatting**: Ruff (`ruff`)
- **Static Type Checking**: MyPy (`mypy` with `pydantic.mypy` plugin in `--strict` mode)

### Planned for Subsequent Authorized Phases
- **Scientific & Numerical Computing**: `numpy`, `scipy`, `pandas` (Phases 3+)
- **Interactive Financial Visualization**: `plotly`
- **Persistence & Database Access**: `sqlalchemy`, `psycopg`, PostgreSQL
- **Containerization & CI/CD**: Docker, GitHub Actions

---

## 3. Architecture Summary

OptionsLab enforces strict inward dependency direction across four primary layers:

1. **Domain Layer (`core/`)**: Pure financial entities (`UnderlyingAsset`, `OptionContract`, `OptionPosition`, `StrategyLeg`, `Strategy`, `MarketQuote`, `CalculationResult`), payoff domain models (`PayoffPoint`, `BreakEvenResult`, `PayoffBound`, `PositionPayoffReport`), Core Options Payoff Engine (`core/payoff.py`), domain enumerations (`core/enums.py`), domain exceptions (`core/exceptions.py`), and shared deterministic validators (`core/validators.py`). Has **zero** dependencies on Streamlit, databases, or environment state.
2. **Configuration & Infrastructure Layer (`config/`)**: Centralized `AppSettings` (`config/settings.py`) and reusable structured logging (`config/logging_config.py`) with UTC ISO-8601 timestamps, duplicate-handler prevention, and automatic credential redaction.
3. **Presentation Layer (`app/`)**: Minimal Streamlit system health entry point (`app/main.py`) consuming `config/` without embedding business logic or exposing sensitive configuration.
4. **Quality Layer (`tests/`)**: Isolated unit tests (`tests/unit/`) and cross-layer integration tests (`tests/integration/`), including AST-enforced dependency boundary verification and headless Streamlit `AppTest` smoke verification.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DOMAIN_MODEL.md](docs/DOMAIN_MODEL.md), and [docs/FINANCIAL_ASSUMPTIONS.md](docs/FINANCIAL_ASSUMPTIONS.md) for detailed specifications.

---

## 4. Local Setup & Installation (Windows / PowerShell)

Use the existing repository virtual environment (`.venv`):

```powershell
# 1. Verify Python version in the virtual environment
.\.venv\Scripts\python.exe --version

# 2. Install synchronized requirements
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

---

## 6. Testing & Quality Commands

Execute the verification suite from the workspace root:

```powershell
# Run full test suite
.\.venv\Scripts\python.exe -m pytest -v

# Run test suite with branch coverage on core/
.\.venv\Scripts\python.exe -m pytest --cov=core --cov-branch --cov-report=term-missing

# Run Ruff linter
.\.venv\Scripts\ruff.exe check .

# Verify code formatting
.\.venv\Scripts\ruff.exe format --check .

# Run strict MyPy static type analysis
.\.venv\Scripts\mypy.exe .
```

---

## 7. Current Implementation Status (Phase 2)

### Implemented and Verified
- **Phase 1 — Engineering Foundation**:
  - Core domain exception hierarchy (`core/exceptions.py`), enumerations (`core/enums.py`), and deterministic validators (`core/validators.py`).
  - Deeply immutable Pydantic v2 domain models (`UnderlyingAsset`, `OptionContract`, `OptionPosition`, `StrategyLeg`, `Strategy`, `MarketQuote`, `CalculationResult`).
  - Centralized environment settings (`config/settings.py`) and structured UTC logging with credential redaction (`config/logging_config.py`).
  - Minimal Streamlit foundation health view (`app/main.py`).
- **Phase 2 — Core Options Payoff Engine**:
  - Payoff domain models (`PayoffPoint`, `BreakEvenResult`, `PayoffBound`, `PositionPayoffReport` in `core/models/payoff.py`).
  - Individual European option expiry payoff and net P&L engine (`core/payoff.py`) supporting `CALL`/`PUT`, `LONG`/`SHORT`, arbitrary contract quantities and multipliers, entry premiums, transaction costs, configurable expiry price grids, analytical break-even detection, maximum profit/loss bounds, and unlimited exposure classification.

### Explicitly Unimplemented Capabilities (Deferred to Future Phases)
- Multi-leg strategy payoff aggregation and multi-break-even detection.
- Black-Scholes-Merton theoretical option pricing.
- Analytical or numerical option Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$).
- Implied volatility numerical solvers and historical volatility estimators.
- Volatility surface interpolation and arbitrage checks.
- Live or historical external market data ingestion and database persistence.
- Portfolio-level aggregation, Monte Carlo simulation, VaR, Expected Shortfall, and stress testing.
- Interactive Streamlit payoff/Greek charts and Excel/PDF export engines.

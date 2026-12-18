# OptionsLab

**Advanced Options Analytics & Risk Intelligence Platform**

OptionsLab is an institutional-grade quantitative options analytics and risk intelligence platform engineered in Python 3.12. It is built incrementally with strict layered architecture, deterministic financial domain contracts, comprehensive automated testing, and static type verification.

---

## 1. Product Overview & Scope

OptionsLab is designed to support multi-phase quantitative derivative analytics:
- Validated financial domain modeling for underlyings, option contracts, directional positions, multi-leg strategies, market quotes, market-data snapshots, and reproducible calculation results.
- Deterministic European options analytics in `core/`: individual option and multi-leg strategy expiry payoffs (`core/payoff.py`, `core/strategy_payoff.py`), non-dividend-paying Black-Scholes-Merton pricing (`core/pricing.py`), certified high-precision `Decimal` analytical Greeks (`core/greeks.py`), and historical/implied volatility, smile, skew, and surface builders (`core/volatility.py`).
- Provider-independent market-data infrastructure in `market_data/`: protocols, retry/timeout/rate-limit/staleness policies, thread-safe TTL/LRU cache, payload normalization, `MockMarketDataProvider`, `MarketDataService`, reusable HTTPS & TLS `wss://` transports, offline NSE/Upstox/Angel One instrument-master normalization, live Upstox REST + Protobuf V3 WebSocket streaming (`UpstoxMarketDataProvider`, `UpstoxWebSocketStreamAdapter`), live Angel One SmartAPI REST + WebSocket v2 binary streaming (`AngelOneMarketDataProvider`, `AngelOneWebSocketStreamAdapter`), read-only multi-provider failover (`FailoverMarketDataProvider`), and bounded streaming orchestration (`WebSocketMarketDataStreamer`).
- Environment-driven configuration with secret isolation and structured credential-redacting logging.
- Planned subsequent phases will add automated Upstox OAuth UI / scheduled instrument-master refresh, multi-leg Greeks aggregation, dividend-adjusted/binomial/Monte Carlo pricing, volatility interpolation, portfolio VaR/Expected Shortfall, interactive Streamlit/Plotly dashboards, reporting exports, persistence, and containerization/CI deployment.

---

## 2. Technology Stack

### Active (Installed & Verified)
- **Language**: Python 3.12 (`3.12.10`)
- **Domain & Data Contracts**: Pydantic v2 (`pydantic`)
- **Configuration Management**: Pydantic Settings (`pydantic-settings`)
- **HTTP Transport Foundation**: HTTPX (`httpx`, used by `market_data/providers/base_http.py`)
- **Presentation Layer**: Streamlit (`streamlit`)
- **Testing & Coverage**: Pytest (`pytest`, `pytest-cov`)
- **Linting & Formatting**: Ruff (`ruff`)
- **Static Type Checking**: MyPy (`mypy` with `pydantic.mypy` plugin in `--strict` mode)

### Planned for Subsequent Authorized Phases
- **Scientific & Numerical Computing**: `numpy`, `scipy`, `pandas` (if required for Monte Carlo / portfolio analytics)
- **Interactive Financial Visualization**: `plotly`
- **Persistence & Database Access**: `sqlalchemy`, `psycopg`, PostgreSQL
- **Containerization & CI/CD**: Docker, GitHub Actions

---

## 3. Architecture Summary

OptionsLab enforces strict inward dependency direction across five primary layers:

1. **Domain Layer (`core/`)**: Pure financial entities (`core/models/`), deterministic payoff, strategy, BSM pricing, analytical Greeks, and volatility analytics engines (`core/payoff.py`, `core/price_grid.py`, `core/strategy_payoff.py`, `core/pricing.py`, `core/greeks.py`, `core/volatility.py`), domain enumerations (`core/enums.py`), domain exceptions (`core/exceptions.py`), and shared deterministic validators (`core/validators.py`). Has **zero** dependencies on Streamlit, HTTP/network libraries, databases, or environment state.
2. **Market Data Layer (`market_data/`)**: Provider-independent protocols (`market_data/protocols.py`), retry/timeout/rate-limit/staleness policies (`market_data/policies.py`), bounded TTL/LRU cache (`market_data/cache.py`), payload normalization (`market_data/normalization.py`), instrument-master registry (`market_data/instruments.py`), service orchestration (`market_data/service.py`), and provider foundations (`market_data/providers/mock.py`, `auth.py`, `base_http.py`, `upstox_instruments.py`).
3. **Configuration & Infrastructure Layer (`config/`)**: Centralized `AppSettings` (`config/settings.py`) and reusable structured logging (`config/logging_config.py`) with UTC ISO-8601 timestamps, duplicate-handler prevention, and automatic credential redaction.
4. **Presentation Layer (`app/`)**: Minimal Streamlit system health entry point (`app/main.py`) consuming `config/` without embedding business logic or exposing sensitive configuration.
5. **Quality Layer (`tests/`)**: Isolated unit tests (`tests/unit/`) and cross-layer integration tests (`tests/integration/`), including AST-enforced dependency boundary verification and headless Streamlit `AppTest` smoke verification.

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

# Run test suite with branch coverage on core/ and market_data/
.\.venv\Scripts\python.exe -m pytest --cov=core --cov=market_data --cov-branch --cov-report=term-missing

# Run Ruff linter
.\.venv\Scripts\ruff.exe check .

# Verify code formatting
.\.venv\Scripts\ruff.exe format --check .

# Run strict MyPy static type analysis
.\.venv\Scripts\mypy.exe .
```

---

## 7. Current Implementation Status (Phases 1–6 & Market Data Stages 7.1–7.4.6)

### Completed and Verified
- **Phase 1 — Engineering Foundation**:
  - Core domain exception hierarchy (`core/exceptions.py`), enumerations (`core/enums.py`), and deterministic validators (`core/validators.py`).
  - Deeply immutable Pydantic v2 domain models (`UnderlyingAsset`, `OptionContract`, `OptionPosition`, `StrategyLeg`, `Strategy`, `MarketQuote`, `CalculationResult`).
  - Centralized environment settings (`config/settings.py`) and structured UTC logging with credential redaction (`config/logging_config.py`).
  - Minimal Streamlit foundation health view (`app/main.py`).
- **Phase 2 — Core Options Payoff Engine**:
  - Payoff and grid domain models (`core/models/payoff.py`, `core/models/price_grid.py`).
  - Individual European option expiry payoff, net P&L, analytical break-even, max profit/loss, unlimited exposure, and spot price-grid evaluation (`core/payoff.py`, `core/price_grid.py`).
- **Phase 3 — Multi-Leg Strategy Engine**:
  - Strategy payoff models (`core/models/strategy_payoff.py`) and exact rational (`Fraction`) + 28-digit `Decimal` multi-leg strategy payoff aggregation, multi-break-even detection, and asymptotic bound classification (`core/strategy_payoff.py`).
- **Phase 4 — Black-Scholes-Merton Pricing**:
  - Pricing domain contracts (`core/models/pricing.py`) and European non-dividend-paying BSM theoretical pricing (`core/pricing.py`), including the deterministic $\sigma = 0$ boundary and isolated `Decimal` context arithmetic.
- **Phase 5 — Analytical Greeks**:
  - Greeks domain models (`core/models/greeks.py`) and single-contract / position-scaled analytical Greeks engine (`core/greeks.py`) computing $\Delta, \Gamma, \mathcal{V}, \Theta, \rho$ via certified high-precision `Decimal` tail arithmetic without intermediate PDF/CDF underflow loss.
- **Phase 6 — Volatility Analytics**:
  - Volatility domain contracts (`core/models/volatility.py`) and calculation engine (`core/volatility.py`) providing log returns, historical volatility estimators, bounded Brent/bisection implied volatility root-finding, and discrete volatility smile, skew, and surface builders (without interpolation or extrapolation).
- **Phase 7.1–7.3 — Market Data Infrastructure**:
  - Market-data domain models (`core/models/market_data.py`), protocols (`market_data/protocols.py`), retry/timeout/rate-limit/staleness policies (`market_data/policies.py`), thread-safe TTL/LRU cache (`market_data/cache.py`), strict `Decimal`/UTC normalization (`market_data/normalization.py`), deterministic `MockMarketDataProvider` (`market_data/providers/mock.py`), and `MarketDataService` analytics integration (`market_data/service.py`).
- **Phase 7.4.1–7.4.6 — Live Providers, Failover & Real-Time WebSocket Streaming**:
  - Indian derivatives provider architecture evaluation (Upstox primary, Angel One SmartAPI secondary).
  - Thread-safe token abstraction (`market_data/providers/auth.py`) and hardened synchronous HTTPS transport (`market_data/providers/base_http.py` using `httpx.Client` with `trust_env=False`, no redirects, header redaction including `X-PrivateKey`, and percent-decoded path/fragment traversal protection).
  - Provider-agnostic O(1)-indexed `InstrumentRegistry` (`market_data/instruments.py`), offline Upstox BOD JSON / `.json.gz` normalization (`market_data/providers/upstox_instruments.py`), and offline Angel One `OpenAPIScripMaster.json` normalization (`market_data/providers/angelone_instruments.py` with exact `/100` `Decimal` strike and tick scaling and strict non-fabrication).
  - Live Upstox REST API adapter (`UpstoxMarketDataProvider` in `market_data/providers/upstox.py`) integrating `/v2/market/status/{exchange}`, `/v2/user/profile`, `/v3/market-quote/quotes`, `/v3/historical-candle/...`, and `/v2/option/chain` via `HttpMarketDataTransport` and `InstrumentRegistry` (offline-verified via `httpx.MockTransport`).
  - Live Angel One SmartAPI REST adapter (`AngelOneMarketDataProvider` & `AngelOneSessionProvider` in `market_data/providers/angelone.py`) integrating `loginByPassword` (ephemeral `SecretStr` credentials), single-retry `generateTokens` refresh on `AG8001`/401 (with concurrency-safe generation guards), `logout`, `getProfile` health probes, simultaneous quote lookup, and supported historical candles (`getCandleData` for `1m`/`5m`/`15m`/`1h`/`1d`), while explicitly raising `ProviderUnavailableError` for unsupported native option chains and `1wk`/`1mo` intervals.
  - Read-only multi-provider failover router (`FailoverMarketDataProvider`, `FailoverPolicy`, `FailoverEvent` in `market_data/routing.py`) with single-pass capability/interval filtering, bounded-deadline lock and request enforcement, strict provenance preservation, and structured failover telemetry.
  - Real-time WebSocket streaming subsystem (`market_data/providers/base_ws.py`, `market_data/streaming.py`, `market_data/providers/upstox_ws.py`, `market_data/providers/angelone_ws.py`) providing TLS `wss://` transport isolation, Upstox Feed V3 `/authorize` + Protobuf binary decoding (`ltpc`, `full`, `option_greeks`, `full_d30`), Angel One SmartAPI WS v2 binary decoding (`LTP`, `QUOTE`, `SNAP_QUOTE` with exact `CDE_FO` `10^7` vs `/100` scaling and `"ping"`/`"pong"` heartbeats), bounded tick buffers with observable backpressure (`DROP_OLDEST`, `DROP_NEWEST`, `RAISE_OVERFLOW`), bounded exponential-backoff reconnection with auth circuit-breaking, and deterministic thread shutdown.

### Partial / Foundational Capabilities
- **Authentication Lifecycle (`market_data/providers/`)**: Upstox `SecretStr` daily Bearer access tokens and Angel One ephemeral MPIN/TOTP login + single-retry `generateTokens` JWT refresh are implemented; automated Upstox interactive OAuth login UI and background BOD/scrip-master refresh remain unimplemented.
- **Angel One SmartAPI Scope (`market_data/providers/angelone.py`, `angelone_ws.py`)**: REST `get_option_chain()` raises `ProviderUnavailableError` (`supports_option_chains = False`) and historical bars exclude `1wk`/`1mo`; WebSocket v2 rejects `OPTION_GREEKS` and `FULL_D30` (`supports_option_greeks = False`).
- **Presentation Layer (`app/main.py`)**: Provides system health and sanitized environment metadata only; interactive analytics views are not yet built.
- **Greeks & Volatility Scope**: Analytical Greeks cover single contracts and positions (not multi-leg strategy aggregation), and volatility surfaces retain discrete observed strikes/expiries without interpolation or arbitrage-free fitting.

### Verification Baseline (Stage 7.4.6)
- **Automated Test Suite**: `676 passed`, `0` failed, `0` skipped (`pytest -v --cov=core --cov=market_data --cov-branch --cov-report=term-missing`), with **89%** combined statement and branch coverage across `core/` and `market_data/` (all REST & WebSocket tests verified deterministically offline via `httpx.MockTransport` and mocked `WebSocketClientConnection`).
- **Linting, Formatting & Typing**: `ruff check .` passed (`0` errors), `ruff format --check .` passed (`106` files formatted), `mypy .` passed (`94` files), and `mypy --strict market_data tests config` passed (`68` files).

### Not Yet Completed (Deferred Roadmap)
- Automated Upstox OAuth login UI and scheduled BOD/scrip-master refresh (Stage 7.4.7+).
- Multi-leg strategy Greeks aggregation, dividend-adjusted / binomial / Monte Carlo pricing, and volatility surface interpolation/arbitrage checks.
- Portfolio-level risk analytics (portfolio aggregation, Value at Risk, Expected Shortfall, and stress testing).
- Interactive Streamlit payoff/Greek/volatility dashboards, Plotly visualizations, and institutional Excel/PDF reporting exports.
- Database persistence (`sqlalchemy`, `psycopg`, PostgreSQL), Docker containerization, and CI/CD deployment pipelines.

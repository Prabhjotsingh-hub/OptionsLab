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
        SCEN["core/scenario.py (Deterministic Scenario, Grid & Taylor Attribution Engine)"]
        PRISK["core/portfolio_risk.py (Portfolio Valuation, VaR/ES, Attribution & Stress Engine)"]
        COV["core/covariance.py (Risk-Factor Alignment, Covariance & Cholesky/Jacobi Engine)"]
        RISK["core/risk.py (Strategy Greeks, Empirical/Historical/Parametric VaR/ES & Monte Carlo Engine)"]
        GRID["core/price_grid.py (Strategy Price Grid & Series Engine)"]
        STRAT["core/strategy_payoff.py (Multi-Leg Strategy Payoff Engine)"]
        PRICE["core/pricing.py (Black-Scholes-Merton Pricing Engine)"]
        GREEK["core/greeks.py (Analytical BSM Greeks Engine)"]
        VOL["core/volatility.py (Historical, Implied, Smile, Skew & Surface Volatility Engine)"]
        PAY["core/payoff.py (Core Options Payoff Engine)"]
        MOD["core/models/* (Pydantic v2 Domain, Strategy, Pricing, Greeks, Volatility & Risk/Scenario Models)"]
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
    PRISK --> COV
    PRISK --> SCEN
    PRISK --> RISK
    PRISK --> GREEK
    PRISK --> PRICE
    PRISK --> PAY
    COV --> MOD
    COV --> VAL
    COV --> ENUM
    COV --> EXC
    SCEN --> RISK
    SCEN --> PRICE
    SCEN --> GREEK
    SCEN --> PAY
    RISK --> GREEK
    RISK --> PAY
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
  - `core/enums.py`: Domain enumerations (`AssetCategory`, `BarInterval`, `OptionType`, `ExerciseStyle`, `SettlementType`, `PositionDirection`, `Moneyness`, `BoundStatus`, `BreakEvenStatus`, `BreakEvenStructureKind`, `StrategyBreakEvenStatus`, `GridGenerationMode`, `DataLatencyClass`, `DataQualityStatus`, `QuotePriceSource`, `TradingSessionStatus`, `CalculationType`, `CalculationStatus`, `Environment`, `LogLevel`, `RiskMeasure`, `RiskMethodology`, `HorizonDayCount`, `ScenarioFactor`, `GreekExposureType`, `ProbabilityMeasure`, `EmpiricalQuantileMethod`, `RiskEstimationFlag`, `MultiPeriodReturnMode`, `ShockMode`, `RateShockUnit`, `PortfolioPositionStatus`, `PortfolioComponentKind`, `PortfolioScenarioKind`, `RiskFactorType`, `AlignmentPolicy`, `CovarianceEstimatorKind`, `OptionMarkBasis`, `PortfolioValuationMethod`).
  - `core/exceptions.py`: Typed exception hierarchy rooted at `OptionsLabError`, `DomainError` (`DomainValidationError`, `CurrencyMismatchError`, `StrategyConsistencyError`, `QuoteConsistencyError`, `PayoffCalculationError`, `UnsupportedContractError`, `PricingCalculationError`, `RiskError` including `PortfolioValidationError`, `PortfolioOwnershipError`, `PortfolioConsistencyError`, `PortfolioResourceLimitError`), `ConfigurationError`, and `MarketDataError` (`ProviderAuthenticationError`, `ProviderRateLimitError`, `ProviderTimeoutError`, `ProviderUnavailableError`, `SymbolNotFoundError`, `ProviderDataNormalizationError`).
  - `core/validators.py`: Deterministic validation primitives for identifiers, trading symbols, ISO 4217 currency codes, strict `Decimal` coercion (rejecting binary `float`), immutable `MappingProxyType` metadata wrapping, calendar `date` enforcement, UTC timestamp normalization, and `calculation_decimal_context()`.
  - `core/models/asset.py`: `UnderlyingAsset` entity.
  - `core/models/option.py`: `OptionContract` entity.
  - `core/models/position.py`: `OptionPosition` entity with unit/contract/total gross premium and signed cash-flow properties.
  - `core/models/strategy.py`: `StrategyLeg` and `Strategy` entities with cross-leg consistency validation and cash-flow aggregates.
  - `core/models/market.py`: `MarketQuote` entity with non-fabricated optional price handling, price/size consistency rules, and `mid_price` / `spread` properties.
  - `core/models/market_data.py`: Pure Phase 7.1 market-data domain contracts (`ProviderCapabilities`, `ProviderHealthStatus`, `OHLCVBar`, `HistoricalOHLCVSeries`, `UnderlyingQuote`, `OptionChainEntry`, `OptionChainSnapshot`).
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
  - `core/models/risk.py` & `core/risk.py`: Pure-`Decimal` Phase 8 risk domain models & resource limits (`MAX_HISTORICAL_LOSS_OBSERVATIONS`, `MAX_MC_EXPIRY_PATHS`, `MAX_MC_HORIZON_PATHS`, `MAX_MC_TIME_STEPS`, `MAX_MC_COMPUTE_OPS`, `MAX_MC_CONFIDENCE_LEVELS`, `LegMarketContext`, `RiskHorizon`, `RiskCalculationMetadata`, `RiskResultMetadata`, `LegGreeksContribution`, `StrategyGreeksSummary`, `EmpiricalVarEsResult`, `HistoricalPriceSeriesInput`, `HistoricalReturnSeriesInput`, `HistoricalVarConfig`, `ParametricVarConfig`, `VarEsResult`, `MonteCarloConfig`, `MonteCarloValuationResult`, `MonteCarloRiskResult`), Strategy Greeks aggregation (`calculate_strategy_greeks`), Empirical/Historical/Parametric Delta-Normal/Exact 1D Quadratic Delta-Gamma VaR & Expected Shortfall (`compute_empirical_var_es`, `calculate_historical_var_es`, `calculate_parametric_delta_normal_var_es`, `calculate_parametric_delta_gamma_var_es`), and reproducible `rng.getrandbits(64)` dyadic Monte Carlo pricing & physical-measure VaR/ES (`calculate_monte_carlo_price`, `calculate_monte_carlo_var_es`).
  - `core/models/scenario.py` & `core/scenario.py`: Pure-`Decimal` Stage 8.3 deterministic scenario models (`ScenarioShockSpec`, `ShockedMarketAssumptions`, `TaylorPnlAttributionResult`, `LegScenarioValuation`, `ScenarioEvaluationResult`, `ScenarioGridSpec`, `ScenarioGridResult`) and scenario/grid/Taylor engine (`build_scenario_grid_shocks`, `calculate_taylor_pnl_attribution`, `evaluate_strategy_scenario`, `evaluate_strategy_scenario_grid`).
  - `core/models/portfolio.py`: Immutable Phase 9.2 portfolio domain models & resource caps (`MAX_PORTFOLIO_POSITIONS`, `MAX_PORTFOLIO_STRATEGIES`, `MAX_PORTFOLIO_ASSETS`, `MAX_PORTFOLIO_CURRENCIES`, `MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS`, `MAX_PORTFOLIO_SIGNIFICAND_DIGITS`, `PortfolioPosition`, `PortfolioStrategy`, `PortfolioCashBalance`, `FxRateQuote`, `Portfolio`, `PortfolioAssetExposure`, `PortfolioCurrencyExposure`, `PortfolioValuation`, `PortfolioRiskContribution`, `PortfolioRiskSummary`, `PortfolioScenarioResult`, `PortfolioRiskReport`) enforcing disjoint ownership, 1-to-1 strategy-leg bijection, lifecycle separation, cash/currency isolation, and algebraic structural invariants.
  - `core/models/covariance.py` & `core/covariance.py`: Pure-`Decimal` Phase 9.3 multi-asset risk-factor alignment, covariance estimation, and PSD factorization contracts (`MAX_RISK_FACTORS = 100`, `MAX_SPECTRAL_DIAG_FACTORS = 60`, `MAX_ALIGNED_OBSERVATIONS = 25_000`, `MAX_JACOBI_SWEEPS = 100`, `RiskFactorKey`, `RiskFactorObservation`, `RiskFactorObservationSeries`, `AlignmentDiagnostics`, `AlignedFactorReturns`, `CovarianceConfig`, `CovarianceDiagnostics`, `CovarianceMatrixSpec`, `CholeskyFactorResult`, `JacobiEigenResult`), canonical ordering (`canonical_sort_risk_factors`), zero-lookahead exact/cutoff alignment (`align_risk_factor_observations`), return/change computation (`compute_factor_changes`), finite-sample/EWMA estimation (`estimate_covariance_matrix`), Complete-Pivoted Cholesky (`compute_pivoted_cholesky`), Symmetric Jacobi eigendecomposition (`compute_jacobi_eigendecomposition`), and PSD validation (`validate_covariance_matrix`), without `float`, `Decimal.ln()`, or artificial diagonal jitter.
  - `core/models/portfolio_valuation.py`, `core/models/portfolio_risk.py`, `core/models/portfolio_stress.py`, `core/_portfolio_attribution.py`, `core/_portfolio_var_engines.py`, `core/_portfolio_stress.py`, & `core/portfolio_risk.py`: Pure-`Decimal` Phase 9.4–9.6 portfolio valuation, deterministic scenario, VaR/ES, attribution, and stress-testing engines (`MAX_PORTFOLIO_SCENARIO_POINTS = 1_000`, `MAX_PORTFOLIO_SCENARIO_REVAL_OPS = 50_000`, `MAX_PORTFOLIO_MC_PATHS = 10_000`, `MAX_PORTFOLIO_MC_OP_BUDGET = 2_000_000`, `MAX_PORTFOLIO_MC_REVAL_OPS = 200_000`, `MAX_PORTFOLIO_MC_TIME_STEPS = 1_000`, `MAX_PORTFOLIO_HISTORICAL_REVAL_OPS = 500_000`, `MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS = 500`, `MAX_STRESS_SCENARIOS_PER_BATCH = 100`, `MAX_STRESS_SHOCKS_PER_SCENARIO = 250`, `MAX_STRESS_REVALUATIONS = 50_000`, `MAX_STRESS_SENSITIVITY_GRID_POINTS = 25`, `MAX_REVERSE_STRESS_ITERATIONS = 80`, `MAX_REVERSE_STRESS_SCAN_POINTS = 41`, `MAX_STRESS_COMPUTE_OPS = 100_000`), implementing `value_portfolio`, `evaluate_portfolio_scenario`, `evaluate_portfolio_scenario_batch`, `build_portfolio_scenario_from_factor_shocks`, `calculate_portfolio_historical_var_es`, `calculate_portfolio_parametric_delta_normal_var_es`, `calculate_portfolio_monte_carlo_var_es`, `attribute_portfolio_scenario_losses`, `build_historical_crisis_scenario`, `build_historical_crisis_scenario_from_returns`, `evaluate_portfolio_stress_scenario`, `evaluate_portfolio_stress_batch`, `evaluate_portfolio_stress_sensitivity`, and `find_reverse_stress_scenario` strictly local-before-FX without leg double counting (`MarketDataService` portfolio orchestration, VaR backtesting, persistence, UI, and execution remain deferred). Phase 9.7 consolidated end-to-end integration (`tests/integration/test_phase9_portfolio_integration.py`), promoted `docs/reports/phase91_portfolio_architecture_report.md` to tracked documentation alongside `docs/reports/phase97_final_portfolio_audit_report.md`, and verified seamless `market_data.alignment` -> `core.covariance` -> `core.portfolio_risk` interoperability.
  - **Public Package Export Boundary (`core/__init__.py`)**: Top-level `core` re-exports all complete Phase 1–8 domain enumerations, exceptions, constants, Pydantic domain models (through `core/models/__init__.py`), and Phase 9.2–9.6 portfolio domain models, enums, exceptions, and pure-`Decimal` engines with zero circular imports and zero private helper leakage.

### B. Configuration & Infrastructure Layer (`config/`)
- **Responsibility**: Manages environment variable loading, settings validation, secret isolation, and structured logging across the application.
- **Modules**:
  - `config/settings.py`: `AppSettings` (via `pydantic-settings`) and `load_settings()` factory translating validation errors into sanitized `ConfigurationError` instances.
  - `config/logging_config.py`: `StructuredLogFormatter`, `OptionsLabStreamHandler`, `configure_logging()`, `get_logger()`, and `redact_sensitive_text()`.

### C. Market Data Infrastructure Layer (`market_data/`)
- **Responsibility**: Provides provider-independent market-data protocols, execution/staleness/rate-limit policies, bounded TTL/LRU caching, strict payload normalization, deterministic mock providers, and analytics orchestration outside `core/`.
- **Modules**:
  - `market_data/protocols.py`: `MarketDataProvider`, `MarketDataCache[T]`, and `ClosableMarketDataProvider` structural typing protocols.
  - `market_data/policies.py`: `RetryPolicy`, `TimeoutPolicy`, `RateLimitPolicy`, `SlidingWindowRateLimiter`, and `StalenessPolicy`.
  - `market_data/cache.py`: Thread-safe `InMemoryMarketDataCache[T]` with exact TTL expiration and LRU eviction.
  - `market_data/instruments.py`: Provider-agnostic `CanonicalInstrumentRecord` (`InstrumentKind`, `InstrumentStatus` including `ACTIVE`, `EXPIRED`, `SUSPENDED`, `INACTIVE`, `UNKNOWN`) and thread-safe copy-on-write `InstrumentRegistry` with deterministic O(1) dictionary indexes (`by_instrument_key`, `by_exchange_token`, `by_trading_symbol`, `by_exchange_trading_symbol`, `by_underlying`, `by_expiry`, `by_strike`, `by_option_type`, `by_option_spec`), explicit ambiguity detection (`AmbiguousInstrumentError`), unsupported-type rejection (`UnsupportedInstrumentError`), and staleness/reference-date guards (`InstrumentRegistryStateError`).
  - `market_data/normalization.py`: Pure adapter-boundary conversion from raw external payloads into `Decimal`/UTC domain models (`normalize_decimal`, `normalize_timestamp`, `normalize_underlying_asset`, `normalize_market_quote`, `normalize_ohlcv_bar`, `normalize_historical_ohlcv_series`, `normalize_underlying_quote`, `normalize_option_contract`, `normalize_option_chain_entry`, `normalize_option_chain_snapshot`).
  - `market_data/alignment.py`: Pure-`Decimal` market-data adapter (`ohlcv_series_to_risk_factor_series`, `fx_quotes_to_risk_factor_series`, `align_market_data_risk_factors`) converting `HistoricalOHLCVSeries` and chronological `FxRateQuote` inputs into validated `RiskFactorObservationSeries` and synchronized `AlignedFactorReturns` via `core.covariance.align_risk_factor_observations` while preserving quality metadata and rejecting missing `adjusted_close` or inverted FX quote directions without silent fallbacks.
  - `market_data/service.py`: Thread-safe `MarketDataService` (plus `TimeoutAwareMarketDataProvider` cooperative per-call timeout protocol and immutable `ChainScenarioAnalysisResult` report container) orchestrating shared-cache symbol invalidation, bounded rate-limiting, retries, end-to-end `TimeoutPolicy.total_timeout_seconds` budget enforcement (across rate-limit waits, deadline-bounded provider-lock acquisition, retry backoffs, attempt boundaries, and post-return deadline recheck), staleness/quality checks, and integration bridges to `core.pricing`, `core.greeks`, `core.volatility`, `core.risk` (`evaluate_historical_var_from_ohlcv`), and `core.scenario` (`evaluate_strategy_scenarios_from_chain` with exact `(option_type, expiration_date, strike_price)` matching, Phase 6 IV inversion, and strict isolation of `provider_*` IV/Greeks). Concurrent calls sharing a `TimeoutAwareMarketDataProvider` are serialized across `apply_timeout_policy()` and operation execution via a deadline-bounded provider-scoped `RLock` registry (weakref/lifetime-tracked across service instances, with a 256-entry bounded LRU fallback only for unowned non-weak-referenceable providers); synchronous providers without `TimeoutAwareMarketDataProvider` cannot be forcibly preempted mid-call in Python.
  - `market_data/providers/auth.py`: Thread-safe `AccessTokenProvider` and `BearerAccessTokenProvider` (`SecretStr`-backed, zero secret leakage).
  - `market_data/providers/base_http.py`: Synchronous pooled `HttpMarketDataTransport` (`httpx.Client` with `trust_env=False`, `follow_redirects=False`, percent-decoded path/fragment traversal protection, RFC 9110 header validation, per-call `TimeoutPolicy`, and HTTP/network exception translation).
  - `market_data/providers/upstox_instruments.py`: Verified Upstox BOD JSON / `.json.gz` parser and normalizer (`normalize_upstox_instrument_record`, `normalize_upstox_instruments`, `load_upstox_instruments_json`, `load_upstox_instruments_gzip` with bounded gzip decompression against memory exhaustion/zip bombs; no network I/O or background refresh).
  - `market_data/providers/upstox.py`: Live Upstox REST API provider (`UpstoxMarketDataProvider`) conforming to `MarketDataProvider`, `ClosableMarketDataProvider`, and `TimeoutAwareMarketDataProvider`, orchestrating `HttpMarketDataTransport`, `AccessTokenProvider`, and `InstrumentRegistry` for `/v2/market/status/{exchange}`, `/v2/user/profile`, `/v3/market-quote/quotes`, `/v3/historical-candle/...`, and `/v2/option/chain` without importing `httpx` directly.
  - `market_data/providers/angelone_instruments.py`: Offline Angel One SmartAPI `OpenAPIScripMaster.json` parser and normalizer (`normalize_angelone_instrument_record`, `normalize_angelone_instruments`, `load_angelone_instruments_json`, `AngelOneNormalizationBatchResult`) with exact `Decimal` `/100` strike and tick scaling, `DDMMMYYYY` expiry parsing, explicit option/futures classification, bounded JSON payload limits, and `source_provider="angelone"`.
  - `market_data/providers/angelone.py`: Live Angel One SmartAPI REST provider (`AngelOneMarketDataProvider`, `AngelOneSessionProvider`) conforming to `MarketDataProvider`, `ClosableMarketDataProvider`, and `TimeoutAwareMarketDataProvider`, orchestrating `HttpMarketDataTransport` and `InstrumentRegistry` without importing `httpx` directly, supporting ephemeral session login (`loginByPassword`), single-retry JWT token refresh (`generateTokens`), `logout`, `getProfile` health probes, simultaneous spot-symbol resolution, FULL quotes, and supported historical candles while raising `ProviderUnavailableError` explicitly for unsupported native option chains and `1wk`/`1mo` intervals.
  - `market_data/routing.py`: Read-only deterministic multi-provider failover router (`FailoverMarketDataProvider`, `FailoverPolicy`, `FailoverEvent`) implementing capability/interval compatibility filtering, single-pass bounded-deadline failover across ordered candidates without loops, provenance preservation (`.source` / `.provider_id`), secret-safe diagnostics, and child resource cleanup.
  - `market_data/providers/base_ws.py`: Hardened synchronous `WebSocketClientTransport` (`websockets` isolated strictly here; enforces TLS `wss://`, `proxy=None`, bounded frame/queue limits, RFC 9110 header checks, secret-redacted error translation, and displaced-handle closure).
  - `market_data/streaming.py`: Provider-agnostic WebSocket streaming runtime (`WebSocketMarketDataStreamer`, `WebSocketStreamAdapter`, `StreamTickEvent`, `StreamStatusEvent`, `StreamMetricsSnapshot`) with bounded tick/status buffers, explicit `BackpressurePolicy` (`DROP_OLDEST`, `DROP_NEWEST`, `RAISE_OVERFLOW`) emitting observable drop events/counters, atomic subscription deduplication/restoration, optional `StalenessPolicy` tick checks, heartbeat monitoring, bounded exponential-backoff reconnection (halting immediately on auth errors), and deterministic worker thread join/wakeup on shutdown.
  - `market_data/providers/upstox_ws.py`: Live Upstox Market Data Feed V3 adapter (`UpstoxWebSocketStreamAdapter`) using `GET /v3/feed/market-data-feed/authorize` (`HttpMarketDataTransport`), programmatic Protobuf V3 wire decoding (`UpstoxFeedResponseProto`), JSON `sub`/`unsub`/`change_mode` control frames, and strict separation of streamed `optionGreeks` from core analytics.
  - `market_data/providers/angelone_ws.py`: Live Angel One SmartAPI WebSocket v2 adapter (`AngelOneWebSocketStreamAdapter`) connecting to `wss://smartapisocket.angelone.in/smart-stream` via `AngelOneSessionProvider.get_websocket_auth_headers`, little-endian binary decoding for `LTP`/`QUOTE`/`SNAP_QUOTE` (with exact `/100` vs `CDE_FO` `/10^7` scaling), `"ping"`/`"pong"` heartbeats, and explicit rejection of unsupported `OPTION_GREEKS` / `FULL_D30`.
  - `market_data/providers/mock.py`: Deterministic, network-free `MockMarketDataProvider`.

### D. Presentation Layer (`app/`)
- **Responsibility**: Renders user-facing Streamlit views and application health state by consuming validated configuration and domain contracts.
- **Modules**:
  - `app/main.py`: Minimal Streamlit application displaying system health status and sanitized environment metadata.

### E. Quality Layer (`tests/`)
- **Responsibility**: Enforces domain invariants, payoff engine mathematics, configuration failure modes, logging idempotency, credential redaction, architectural import boundaries, and headless UI startup.

---

## 3. Dependency Direction Rules

1. **`core/` is the innermost layer**:
   - `core/` depends only on the Python 3.12 standard library and `pydantic`.
   - `core/` **must never** import `streamlit`, `sqlalchemy`, `psycopg`, `config`, `app`, or `market_data`.
   - This rule is enforced automatically by `test_domain_layer_has_zero_forbidden_dependencies` in `tests/integration/test_foundation_integration.py` and `test_market_data_exports_and_architecture_boundaries` in `tests/unit/test_market_data_provider_protocols.py`.
2. **`config/` and `market_data/` depend inward on `core/`**:
   - `config/` reuses `core.enums`, `core.exceptions`, and `core.validators` and never imports `app/` or `streamlit`.
   - `market_data/` depends inward on `core/` (and never `streamlit`, `sqlalchemy`, or `psycopg`).
3. **`app/` depends on `config/`, `market_data/`, and `core/`**:
   - `app/main.py` orchestrates startup initialization and UI rendering without duplicating validation rules.

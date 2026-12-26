# OptionsLab Phase 12 — Strategy Recommendations & Signal Engine Architecture

**Document Status:** Phase 12.1 Architecture Specification — **Synchronized with Phase 12.8 Final Implementation**

**Phase 12.1 Design Baseline:** `ae610503e611d99f093d3acedb3a47e208117b36` (`chore(ml): close phase 11 forecasting and validation foundation`)

**Scope Boundary:** Defines top-level `strategy/` modular monolith, domain contracts, verified Phase 1–11 API integrations, dependency DAG, error/provenance controls, and unified Phase 12.8 orchestration (`strategy/pipeline.py` and lazy `strategy/__init__.py`). Strictly separates **analytical strategy recommendations** from **executable broker trading instructions**.

---

## 1. Architectural Vision & Core Design Principles

1. **Analytical Decision Support, Never Auto-Execution:**
   The Strategy Recommendations & Signal Engine produces auditable, reproducible, explainable **research and analytical recommendations** (`StrategyPipelineResult` containing `RankedStrategyEntry`, `StrategyExplanationReport`, and `StrategyValidationReport`). It NEVER places orders, routes broker traffic, holds order-management state, or emits live trading instructions (`BrokerOrderRequest` or exchange execution payloads remain outside Phase 12 scope).
2. **Modular Monolith Outside `core/`:**
   All new strategy intelligence modules reside under a single top-level package `strategy/`, completely outside `core/`, `market_data/`, `backtesting/`, `ml/`, `config/`, and `app/`. No dependency arrow points backward into Phases 1–11; all Phase 1–11 packages remain untouched.
3. **Reuse Over Reimplementation:**
   Option payoff math, BSM pricing, analytical Greeks, scenario grids, volatility analytics, portfolio VaR/ES/stress testing, fee/margin/liquidity models, and walk-forward validation reuse verified Phase 1–11 public engines cleanly without duplicate math.
4. **Epistemic Honesty & Provenance Carry-Through:**
   Every input, intermediate score, and output carries explicit `EpistemicOriginTag` provenance (`OBSERVED_L1`, `OBSERVED_EOD_SETTLEMENT`, `ML_CALIBRATED_EMPIRICAL`, `DERIVED_ANALYTICS`, `THEORETICAL_BSM`, `SYNTHETIC_TEST`), freshness timestamps, and ML validation status (`ValidationVerdict`, `EmpiricalValidationStatus`). Synthetic, delayed, stale, or unvalidated inputs can NEVER masquerade as empirically validated live market intelligence.
5. **Dual-Precision Discipline (`Decimal` Money / Physical-Probability `float64` Boundary):**
   Option strikes, spot prices, bid/ask/mid premiums, quantities, multipliers, initial cash flows, transaction costs, margins, break-even prices, scenario P&Ls, and portfolio VaR/ES execute through `core/` and `backtesting/` isolated `Decimal` contexts (`ROUND_HALF_EVEN`). Physical density integration and utility computations validate finiteness explicitly and convert probability/summary values via bounded string-formatted `Decimal` adapters (never raw `Decimal(float)`).
6. **Fail-Closed Gatekeeping:**
   Missing required chain quotes, expired/halted sessions, stale underlying feeds, missing margin/fee schedules, synthetic-only ML artifacts in live analytical mode, or unsupported leg structures trigger explicit `StrategyRejectionRecord` or structured exceptions rather than silent fallback defaults.

---

## 2. Verified Phase 1–11 Reusable Infrastructure & Discovered Constraints

Inspected directly against commit `ae610503e611d99f093d3acedb3a47e208117b36`:

| Subsystem | Verified Public Interfaces Reused by `strategy/` | Explicit Capability Limits Discovered |
|---|---|---|
| **Phases 1–3 (`core.models`, `core.payoff`, `core.strategy_payoff`)** | `UnderlyingAsset`, `OptionContract`, `OptionPosition`, `Strategy`, `StrategyLeg`, `analyze_strategy_payoff`, `calculate_strategy_break_even`, `calculate_strategy_max_profit`, `calculate_strategy_max_loss`, `validate_strategy_for_expiry_payoff` | Strictly `ExerciseStyle.EUROPEAN`; `StrategyLeg` accepts only `OptionContract` (**no spot equity or futures leg**); `validate_strategy_for_expiry_payoff` rejects differing `expiration_date` across legs (`StrategyConsistencyError`); `OptionContract.settlement_type` is optional (`None`), whereas margin calculations require non-`None` `SettlementType`. |
| **Phases 4–6 (`core.pricing`, `core.greeks`, `core.volatility`)** | `calculate_bsm_contract_price`, `calculate_bsm_contract_greeks`, `calculate_strategy_greeks`, `build_volatility_smile`, `calculate_volatility_skew`, `build_volatility_surface`, `calculate_historical_volatility_from_prices`, `calculate_implied_volatility` | Zero-dividend BSM (`q=0`, `ACT/365`, continuous compounding); `calculate_historical_volatility_from_observations` enforces equal microsecond spacing (unsuitable for irregular NSE trading days across weekends/holidays, so use `calculate_historical_volatility_from_prices`); `VolatilitySurface` permits only ONE `OptionType` (`CALL` OR `PUT`); `VolatilitySkewResult` exposes `strike_skew` & `log_moneyness_slope` (no `risk_reversal` field); no continuous inter-expiry IV interpolation exists. |
| **Phase 7 (`market_data`)** | `MarketDataService`, `UnderlyingQuote`, `OptionChainSnapshot`, `OptionChainEntry`, `MarketQuote`, `StalenessPolicy`, `InstrumentRegistry`, `CanonicalInstrumentRecord` | `StalenessPolicy` (`extra="forbid"`) exposes `max_quote_age_seconds`, `allow_stale_quotes`, `allow_indicative_quotes`, `reject_future_quotes` (separate policy instances needed per feed); `AngelOneMarketDataProvider` raises `ProviderUnavailableError` on REST option chains; historical NSE archives are absent in the repo. |
| **Phase 8 (`core.scenario`, `core.risk`)** | `evaluate_strategy_scenario`, `evaluate_strategy_scenario_grid`, `calculate_taylor_pnl_attribution`, `calculate_historical_var_es`, `calculate_parametric_delta_normal_var_es`, `calculate_parametric_delta_gamma_var_es`, `calculate_monte_carlo_var_es`, `ProbabilityMeasure` (`PHYSICAL` / `RISK_NEUTRAL`), `compute_empirical_var_es` | `evaluate_strategy_scenario` and parametric VaR/ES reject horizons exceeding/at `min(leg.time_to_expiration)`; `ScenarioShockSpec` applies ONE uniform `vol_shock_value` across all legs (cannot shock front vs back IV separately); `calculate_monte_carlo_var_es` (`MonteCarloConfig.horizon: RiskHorizon`) steps multi-expiry strategies past `T_front` when `include_theta_carry=True` and `calendar_days > 0`, but models constant-vol GBM (`L = V_0 - V_h`) excluding entry premiums, fees, and `POP_P`. |
| **Phase 9 (`core.portfolio_risk`, `core.covariance`, `core.models.portfolio`)** | `Portfolio`, `PortfolioStrategy`, `PortfolioCashBalance`, `FxRateQuote`, `value_portfolio`, `calculate_portfolio_historical_var_es`, `calculate_portfolio_parametric_delta_normal_var_es`, `calculate_portfolio_monte_carlo_var_es`, `evaluate_portfolio_scenario`, `evaluate_portfolio_stress_scenario`, `evaluate_portfolio_stress_batch`, `attribute_portfolio_scenario_losses`, `PortfolioAssetExposure` | `Portfolio` holds `OptionPosition`, `PortfolioStrategy`, `PortfolioCashBalance` (**no spot/futures holdings**; no encumbered cash-collateral lock enforcement); `calculate_portfolio_historical_var_es` requires `AlignedFactorReturns` (NOT `CovarianceMatrixSpec`), while MC/parametric take `CovarianceMatrixSpec`; `evaluate_portfolio_stress_batch` requires caller-supplied `StressScenarioSet` / `PortfolioStressScenario` sequence; `PortfolioRiskSummary.hhi_risk_concentration` uses `\|ES\|` on `ASSET` OR `CURRENCY` (switches to `CURRENCY` when nonzero FX cash exists), so asset notional shares (`PortfolioAssetExposure.gross_notional_concentration_share`) must be checked directly. |
| **Phase 10 (`market_data.historical`, `backtesting`)** | `CausalDataView`, `SimulationClock`, `HistoricalOptionQuote`, `HistoricalOptionChainSnapshot`, `HistoricalExchangeCalendar`, `VersionedFeeScheduleRegistry`, `calculate_transaction_costs`, `evaluate_quote_liquidity`, `price_order_against_quote`, `VersionedMarginScheduleRegistry`, `compute_margin_requirement`, `process_contract_expiry_settlement`, `FourLedgerAccountant`, `generate_walk_forward_folds`, `HoldoutRegistry`, `run_controlled_parameter_selection`, `run_execution_friction_sweep`, `evaluate_var_backtest`, `evaluate_es_calibration`, `compute_deflated_sharpe_ratio`, `compute_benjamini_hochberg_fdr`, `compute_block_bootstrap_ci` | `evaluate_quote_liquidity` and `price_order_against_quote` take `HistoricalOptionQuote` + `HistoricalDataGrade` (requiring an explicit adapter from Phase 7 `OptionChainEntry`); EOD Bhavcopy (`SILVER` grade, `EXCHANGE_SETTLEMENT`, `bid=None, ask=None`) is rejected as L1 depth; `compute_margin_requirement` applies `defined_risk_spread_cap_enabled` ONLY when `spread_groups` are explicitly passed; `run_execution_friction_sweep` scales slippage bps/fees/impact/EOD fallback bps, NOT observed L1 `(ask - bid)` spreads; `evaluate_var_backtest` runs VaR tests only while Acerbi–Székely ES tests live in `evaluate_es_calibration`. |
| **Phase 11 (`ml`)** | `CausalFeaturePipeline`, `RegimeInferenceResult`, `CanonicalRegimeLabel`, `RegimeTrendDescriptor`, `TargetSpecification`, `TargetUnit`, `CalibratedForecastOutput`, `PredictionIntervalOutput`, `ModelDisagreementEstimate`, `ComprehensiveWalkForwardReport`, `ValidationVerdict`, `EmpiricalValidationStatus`, `ModelRegistry`, `ModelVersionRecord`, `ModelLifecycleState`, `MonitoringReport` | `ModelLifecycleState` has no `SYNTHETIC_ONLY` member (check `ModelVersionRecord.is_synthetic_data`, `ValidationVerdict.SYNTHETIC_FIXTURE_ONLY`, and `EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY`); `CalibratedForecastOutput` holds one target at a time; `PredictionIntervalOutput` carries 3 interval points (`point_prediction`, `lower_bound`, `upper_bound` at single `nominal_coverage`); `RuleBasedHysteresisClassifier` emits 3 states (`LOW_VOLATILITY`, `NORMAL_VOLATILITY`, `HIGH_VOLATILITY_STRESS`). |

---

## 3. Target Top-Level Package Structure (`strategy/`)

```text
OptionsLab/
├── core/                      # UNTOUCHED Phases 1–9 pure-Decimal engines
├── market_data/               # UNTOUCHED Phase 7 & 10.2–10.3 adapters, instruments & stores
├── backtesting/               # UNTOUCHED Phase 10.4–10.9 replay, execution, accounting, validation
├── ml/                        # UNTOUCHED Phase 11 causal features, regimes, forecasting, registry
├── config/                    # Read-only AppSettings
├── app/                       # Downstream UI consumer (future stage)
└── strategy/                  # NEW MODULAR MONOLITH (uses stdlib + pydantic + workspace packages)
    ├── __init__.py            # Stage 12.8 lazy PEP 562 public exports (141 symbols, zero eager side effects)
    ├── enums.py               # Strategy families, support levels, pipeline stages, statuses, rejection codes
    ├── exceptions.py          # Fail-closed StrategyEngineError hierarchy
    ├── models.py              # Immutable Pydantic v2 schemas, configs, weights, InvalidationTrigger, pipeline contracts
    ├── context.py             # Component A: Market Context Engine + ChainQuoteUniverse builder
    ├── universe.py            # Component B: Strategy Universe & Capability Truth Registry
    ├── generator.py           # Component C: Candidate Generator, Quote Adapter, Liquidity & Margin Filter
    ├── evaluator.py           # Component D: Dual-Measure (P vs Q) Evaluation & Friction Calculator
    ├── portfolio_overlay.py   # Component G: Phase 9 Portfolio Compatibility & Collateral Netting
    ├── ranking.py             # Component E: Invariant-Scaled Pareto & Calibrated Utility Selector
    ├── explainer.py           # Component F: Structured Rationale, Rejections & Invalidation Engine
    ├── validation.py          # Walk-Forward Strategy Validation, Spread Stress, ES/DSR/FDR & Holdout
    └── pipeline.py            # Stage 12.8 Orchestrator: run_strategy_pipeline / generate_strategy_recommendations
```

*(Note on tooling configuration: `strategy/` introduces **zero new PyPI dependencies** beyond `[project.dependencies]` plus existing optional `numpy>=1.26.0` under `[project.optional-dependencies] ml`. In Stage 12.8, `pyproject.toml` added `"strategy*"` to `setuptools.packages.find.include` and `"strategy"` to `coverage.run.source`, `ruff.lint.isort.known-first-party`, and `mypy.files` so strict MyPy and branch coverage cover `strategy/` alongside existing packages.)*

### Verified Acyclic Dependency DAG (Implemented Phases 12.2–12.8)

```mermaid
flowchart TD
    MODELS["strategy/enums.py + exceptions.py + models.py"]
    CORE["core/ (Pricing, Payoff, Greeks, Vol, Scenario, PortfolioRisk)"]
    MD["market_data/ (Quotes, Chains, Instruments, Staleness, Historical)"]
    BT["backtesting/ (CausalDataView, Liquidity, Fees, Margin, Validation)"]
    ML["ml/ (Regime, CalibratedForecast, Registry, Validation, Monitoring)"]

    MD --> CTX["strategy/context.py (A)"]
    ML --> CTX
    CORE --> CTX
    MODELS --> CTX

    MODELS --> UNIV["strategy/universe.py (B)"]
    CORE --> UNIV
    ML --> UNIV

    CTX --> GEN["strategy/generator.py (C)"]
    UNIV --> GEN
    CORE --> GEN
    MD --> GEN
    BT --> GEN
    MODELS --> GEN

    CTX --> EVAL["strategy/evaluator.py (D)"]
    GEN --> EVAL
    CORE --> EVAL
    BT --> EVAL
    ML --> EVAL
    MODELS --> EVAL

    EVAL --> PORT["strategy/portfolio_overlay.py (G)"]
    CORE --> PORT
    BT --> PORT
    MODELS --> PORT

    EVAL --> RANK["strategy/ranking.py (E)"]
    PORT --> RANK
    MODELS --> RANK

    CTX --> EXPL["strategy/explainer.py (F)"]
    EVAL --> EXPL
    PORT --> EXPL
    RANK --> EXPL
    MODELS --> EXPL

    MD --> SVAL["strategy/validation.py"]
    BT --> SVAL
    ML --> SVAL
    MODELS --> SVAL

    CTX --> PIPE["strategy/pipeline.py"]
    GEN --> PIPE
    EVAL --> PIPE
    PORT --> PIPE
    RANK --> PIPE
    EXPL --> PIPE
    SVAL --> PIPE
    CORE --> PIPE
    MD --> PIPE
    BT --> PIPE
    ML --> PIPE
    MODELS --> PIPE

    PIPE --> INIT["strategy/__init__.py (PEP 562 Lazy Exports)"]
```

*(Deviation Note vs. Phase 12.1 Design Sketch: Phase 12.1 originally sketched `pipeline.py` in Stage 12.6 upstream of `validation.py`. During Stages 12.6–12.8 implementation, `ranking.py` was completed in Stage 12.6, `explainer.py` and `validation.py` were completed in Stage 12.7 with zero imports of `pipeline.py`, and `pipeline.py` was placed in Stage 12.8 at the top orchestration tier calling all components—including Stage 8 `assess_empirical_data_availability` / `validate_strategy_evidence`—preserving a strictly acyclic DAG.)*

---

## 4. End-to-End Data Flow Architecture

```mermaid
sequenceDiagram
    participant Caller as "Researcher / Backtest Replay / UI"
    participant Ctx as "A. Market Context Engine"
    participant Univ as "B. Strategy Universe"
    participant Gen as "C. Candidate Generator"
    participant Eval as "D. Strategy Evaluator"
    participant Port as "G. Portfolio Overlay"
    participant Rank as "E. Ranking & Selection"
    participant Expl as "F. Explanation Engine"

    Caller->>Ctx: UnderlyingQuote, OptionChain, HistoricalBars, RiskFreeRate, ML Artifacts, OperatingMode
    Ctx-->>Ctx: Verify causality, StalenessPolicy, origin tags, ML ValidationVerdict & Monitoring status
    Ctx->>Univ: MarketContextSnapshot + ChainQuoteUniverse
    Univ->>Gen: Eligible StrategyArchetypeSpecs (excluding unsupported/policy-barred families)
    Gen-->>Gen: Normalize quotes -> HistoricalOptionQuote, filter L1 spread/depth/freeze/margin -> StrategyCandidateSpec
    Gen->>Eval: Eligible Candidates + Generator Rejection Ledger
    Eval-->>Eval: Core payoff/Greeks/grid + Physical (P) joint scenario EV/POP/ES + Exit/Exercise STT & Fees
    Eval->>Port: Evaluated Candidates
    Port-->>Port: Merge candidate + encumbered collateral -> Phase 9 value_portfolio, VaR/ES, Asset Share, Stress
    Port->>Rank: Standalone & Portfolio-Adjusted Candidates
    Rank-->>Rank: Hard Feasibility Gates -> Aligned 5-Objective Pareto -> Invariant-Scaled Utility & Sensitivity
    Rank->>Expl: Top Recommendations + All Rejections
    Expl-->>Caller: Immutable StrategyPipelineResult (Analytical Only + Structured InvalidationTriggers + Empirical Status)
```

---

## 5. Core Enumerations (`strategy/enums.py`)

| Enum | Members | Purpose |
|---|---|---|
| `OperatingMode` | `HISTORICAL_BACKTEST`, `SYNTHETIC_RESEARCH`, `LIVE_ANALYTICAL` | Controls strictness of observed-data and empirical-ML validation gates. |
| `StrategyFamily` | `LONG_CALL`, `LONG_PUT`, `CASH_SECURED_PUT`, `BULL_CALL_SPREAD`, `BEAR_PUT_SPREAD`, `BULL_PUT_SPREAD`, `BEAR_CALL_SPREAD`, `LONG_STRADDLE`, `SHORT_STRADDLE`, `LONG_STRANGLE`, `SHORT_STRANGLE`, `IRON_CONDOR`, `IRON_BUTTERFLY`, `CALENDAR_SPREAD`, `DIAGONAL_SPREAD`, `COVERED_CALL`, `PROTECTIVE_PUT` | Complete catalog of Phase 12 strategy archetypes. |
| `StrategySupportLevel` | `FULLY_SUPPORTED_SAME_EXPIRY`, `CONDITIONALLY_SUPPORTED_HORIZON_ONLY`, `UNSUPPORTED_REQUIRES_UNDERLYING_LEG` | Explicitly distinguishes fully supported same-expiry structures from horizon-only spreads and deferred spot-option structures. |
| `PayoffRiskProfile` | `DEFINED_RISK_DEBIT`, `DEFINED_RISK_CREDIT`, `ASYMMETRIC_LONG_OPTIONALITY`, `CASH_SECURED_DOWNSIDE`, `UNDEFINED_UPSIDE`, `UNDEFINED_TWO_SIDED_TAIL_EXPOSED` | Accurate tail-exposure classification matching `[0, +inf)` expiry bounds. |
| `MarketContextStatus` | `VALID_OBSERVED`, `VALID_SYNTHETIC_RESEARCH`, `DEGRADED_FALLBACK_ONLY`, `BLOCKED_STALE_DATA`, `BLOCKED_MISSING_CHAIN`, `BLOCKED_CAUSALITY`, `BLOCKED_SESSION_HALTED` | Prevents silent execution on invalid context. |
| `EpistemicOriginTag` | `OBSERVED_L1`, `OBSERVED_EOD_SETTLEMENT`, `ML_CALIBRATED_EMPIRICAL`, `DERIVED_ANALYTICS`, `THEORETICAL_BSM`, `SYNTHETIC_TEST` | Provenance class mapping cleanly from observed/empirical to synthetic. |
| `PhysicalDistributionSource` | `ML_CALIBRATED_STUDENT_T`, `HISTORICAL_EMPIRICAL_SCALED`, `THEORETICAL_PROXY_GBM`, `DEGRADED_UNAVAILABLE` | Discloses exactly how $f_{\mathbb{P}}(S_{t+h}, \sigma_{t+h})$ was constructed. |
| `LiquidityAssessmentStatus` | `PASS_L1_DEPTH`, `PASS_ESTIMATED_VOLUME`, `WARN_WIDE_SPREAD`, `FAIL_INSUFFICIENT_LIQUIDITY`, `FAIL_EOD_NOT_L1`, `FAIL_NO_QUOTE` | Maps `evaluate_quote_liquidity` results to candidate gatekeeping. |
| `MarginAssessmentStatus` | `WITHIN_CAPITAL_BUDGET`, `FAIL_EXCEEDS_MAX_RISK_BUDGET`, `FAIL_MARGIN_SCHEDULE_MISSING`, `FAIL_PORTFOLIO_MARGIN_BREACH` | Tracks margin schedule resolution and budget sufficiency. |
| `PortfolioCompatibilityStatus` | `DIVERSIFYING_ACCEPTABLE`, `NEUTRAL_WITHIN_LIMITS`, `CONCENTRATION_WARNING`, `BLOCKED_VAR_ES_LIMIT`, `BLOCKED_GREEK_LIMIT`, `BLOCKED_STRESS_LOSS`, `BLOCKED_CASH_SHORTFALL`, `NOT_ASSESSED_NO_PORTFOLIO` | Tracks Phase 9 incremental portfolio risk impact. |
| `RecommendationStatus` | `RECOMMENDED_ANALYTICAL`, `ALTERNATIVE_ELIGIBLE`, `REJECTED_FILTERED`, `ABSTAINED_INSUFFICIENT_EVIDENCE` | Enforces strictly analytical labeling (never order placement instructions). |
| `RejectionReasonCode` | `UNSUPPORTED_STRATEGY_FAMILY`, `STALE_MARKET_DATA`, `UNVALIDATED_ML_FORECAST`, `REGIME_ABSTAINED_OR_UNCERTAIN`, `MISSING_OR_ONE_SIDED_QUOTE`, `SPREAD_EXCEEDS_THRESHOLD`, `ZERO_LIQUIDITY_OR_EOD_ONLY`, `MISSING_FEE_OR_MARGIN_SCHEDULE`, `MISSING_SETTLEMENT_TYPE`, `PHYSICAL_EXPIRY_WEEK_BLOCKED`, `EX_DIVIDEND_CARRY_BLOCKED`, `NEGATIVE_NET_EXPECTED_VALUE`, `FAILS_COST_FRICTION_STRESS`, `EXCEEDS_CAPITAL_OR_MARGIN`, `UNDEFINED_RISK_BLOCKED`, `PORTFOLIO_CONCENTRATION_BREACH`, `PORTFOLIO_VAR_ES_BREACH`, `PORTFOLIO_GREEK_BREACH`, `PORTFOLIO_STRESS_BREACH`, `PORTFOLIO_CASH_SHORTFALL`, `DOMINATED_ON_RISK_RETURN` | Complete lossless rejection taxonomy. |
| `TriggerComparisonOperator` | `LT`, `LE`, `GT`, `GE`, `OUTSIDE_RANGE`, `INSIDE_RANGE`, `EQUALS` | Enables unambiguous machine-checkable `InvalidationTrigger` semantics. |
| `WeightCalibrationStatus` | `EQUAL_WEIGHT_UNOPTIMIZED`, `WALK_FORWARD_CALIBRATED`, `SINGLE_RATIO_SORT` | Explicitly identifies whether ranking weights underwent Phase 10.8 validation. |
| `StrategyValidationVerdict` | `EMPIRICALLY_VALIDATED`, `INCONCLUSIVE_INSUFFICIENT_DATA`, `FAIL_FRICTION_FRAGILE`, `FAIL_BENCHMARK_NOT_BEATEN`, `FAIL_INSTABILITY_ACROSS_FOLDS`, `FAIL_TAIL_RISK_EXCEEDED`, `FAIL_HOLDOUT_DEGRADATION`, `FAIL_UNVALIDATED_ML_DEPENDENCY`, `FAIL_LEAKAGE_DETECTED`, `SYNTHETIC_FIXTURE_ONLY` | Strategy-level backtest verdict (mapped alongside ML `ValidationVerdict` on forecast inputs). |
| `PipelineStageName`, `PipelineStageStatus`, `PipelineOutcomeStatus` | Ordered 8-stage names, explicit `COMPLETED..FAILED/SKIPPED/UNAVAILABLE` stage statuses, and `RECOMMENDATIONS_PRODUCED`, `PARTIAL_RECOMMENDATIONS_PRODUCED`, `NO_ELIGIBLE_CANDIDATES`, `BLOCKED_INVALID_CONTEXT`, `FAILED_UPSTREAM_UNAVAILABLE` | Explicit Phase 12.8 unified pipeline orchestration & partial-result observability. |

*(Additional implemented Stage 12.3–12.7 enums in `strategy/enums.py`: `StrikeSelectionMode`, `ExpirySelectionMode`, `EvaluationMetricStatus`, `EvaluationStatus`, `PortfolioConstraintStatus`, `PortfolioBreachTransition`, `CalibrationAvailabilityStatus`, `ObjectiveOptimizationDirection`, `ExplanationCompletenessStatus`, `DecisionRootCauseCategory`, `ValidationDimension`, `ValidationEvidenceStatus`, `StrategyBenchmarkRole`.)*

---

## 6. Domain Models, Configuration Contracts & Exceptions (`strategy/models.py`, `strategy/exceptions.py`)

### A. Core Immutable Domain Models (`ConfigDict(frozen=True, extra="forbid")`)

1. **`ProvenanceAttestation`**: `data_origins: tuple[EpistemicOriginTag, ...]`, `is_synthetic: bool`, `model_provenance_by_target: Mapping[str, ModelProvenanceSummary]` (capturing per-target `model_id`, `version_id`, `lifecycle_state: ModelLifecycleState`, `is_synthetic_data`, `validation_report_id`, `validation_verdict: ValidationVerdict | None`, `empirical_status: EmpiricalValidationStatus | None`, `monitoring_status: MonitoringAlertSeverity | None`), `observed_at_utc: datetime`, `available_at_utc: datetime`, `staleness_seconds: Decimal`.
2. **`ChainContractQuote`**: Normalized option quote record pairing `contract: OptionContract` (with non-`None` `settlement_type: SettlementType` and positive `multiplier`), `canonical_record: CanonicalInstrumentRecord | None`, `historical_quote: HistoricalOptionQuote`, `quote_grade: HistoricalDataGrade`, `data_quality: DataQualityStatus`, `bsm_implied_vol: Decimal | None`, `bsm_delta: Decimal | None`.
3. **`ChainQuoteUniverse`**: Immutable carrier output alongside `MarketContextSnapshot` containing `underlying_asset: UnderlyingAsset`, `valuation_timestamp: datetime`, `risk_free_rate: Decimal`, `entries: tuple[ChainContractQuote, ...]`, and `universe_checksum_sha256: str`. Ensures Component C & D access full quote books without duplicating `OptionChainSnapshot` inside every summary report.
4. **`ForecastDistributionInput`**: Routed Phase 11 signals keyed strictly by `(TargetUnit, horizon_bars)` — optional `direction_forecast: CalibratedForecastOutput | None` (`BINARY_CLASS`), `return_forecast: CalibratedForecastOutput | None` (`LOG_RETURN`), `volatility_forecast: CalibratedForecastOutput | None` (`ANNUALIZED_VOLATILITY | LOG_VARIANCE | ANNUALIZED_VARIANCE`), rejecting ambiguous duplicate targets with identical `(unit, horizon_bars)`.
5. **`VolatilitySurfaceSummary`**: Derived from `OptionChainSnapshot` for calls and puts **separately**: `call_surface: VolatilitySurface | None`, `put_surface: VolatilitySurface | None`, `call_skew: VolatilitySkewResult | None`, `put_skew: VolatilitySkewResult | None`, `atm_iv_call: Decimal | None`, `atm_iv_put: Decimal | None`, `matched_delta_risk_reversal_25d: Decimal | None`, `trailing_hv_20d: Decimal | None`.
6. **`MarketContextSnapshot`**: `context_id: str`, `as_of_utc: datetime`, `operating_mode: OperatingMode`, `underlying_asset: UnderlyingAsset`, `spot_price: Decimal`, `risk_free_rate: Decimal`, `session_status: TradingSessionStatus`, `option_chain_digest_sha256: str | None`, `volatility_summary: VolatilitySurfaceSummary | None`, `regime_result: RegimeInferenceResult | None`, `forecasts: ForecastDistributionInput | None`, `context_status: MarketContextStatus`, `provenance: ProvenanceAttestation`.
7. **`StrategyArchetypeSpec`**: `family: StrategyFamily`, `support_level: StrategySupportLevel`, `risk_profile: PayoffRiskProfile`, `leg_count: int`, `requires_same_expiry: bool`, `min_dte_days: int`, `supported_asset_categories: tuple[AssetCategory, ...]`, `compatible_regimes: tuple[CanonicalRegimeLabel, ...]`, `limitations: tuple[str, ...]`.
8. **`StrategyCandidateSpec`**: `candidate_id: str`, `family: StrategyFamily`, `support_level: StrategySupportLevel`, `strategy: core.models.strategy.Strategy`, `leg_market_contexts: tuple[LegMarketContext, ...]`, `evaluation_horizon_days: int`, `liquidity_status: LiquidityAssessmentStatus`, `margin_status: MarginAssessmentStatus`, `entry_execution_cost: TransactionCostBreakdown`, `estimated_entry_slippage_cost: Decimal`, `initial_margin_required: Decimal`, `capital_required: Decimal`.
9. **`InvalidationTrigger`**: `trigger_id: str`, `metric_name: str`, `operator: TriggerComparisonOperator`, `threshold_lower: Decimal | None`, `threshold_upper: Decimal | None`, `expected_direction_description: str` (unambiguous machine-checkable boundary).
10. **`StrategyEvaluationMetrics`**:
    - `physical_source: PhysicalDistributionSource`
    - `physical_expected_net_pnl: Decimal`, `physical_return_on_capital: Decimal`, `physical_probability_of_profit: Decimal`, `physical_var_95: Decimal`, `physical_es_95: Decimal`, `physical_var_99: Decimal`, `physical_es_99: Decimal`
    - `theoretical_mid_ev: Decimal`, `entry_slippage_cost: Decimal`, `estimated_exit_friction: Decimal`, `open_fees_and_taxes: Decimal`, `expected_exit_settlement_fees: Decimal`, `net_expected_pnl_after_costs: Decimal`, `net_ev_under_15x_friction: Decimal`
    - `forecast_uncertainty_pnl_band: Decimal`, `model_disagreement_pnl_impact: Decimal | None`
    - `payoff_report: StrategyPayoffReport | None` (`None` unless `FULLY_SUPPORTED_SAME_EXPIRY`), `greeks: StrategyGreeksSummary`, `scenario_grid: ScenarioGridResult`, `risk_neutral_itm_proxy: Decimal | None` (explicitly tagged `RISK_NEUTRAL_PROXY`, never POP), `max_loss_magnitude: Decimal | None` (`None` when `BoundStatus.UNLIMITED`), `practical_gap_loss_magnitude: Decimal`, `settlement_warnings: tuple[str, ...]`.
11. **`PortfolioImpactAssessment`**: `portfolio_id: str | None`, `compatibility_status: PortfolioCompatibilityStatus`, `baseline_var_95: Decimal | None`, `pro_forma_var_95: Decimal | None`, `incremental_var_95: Decimal | None`, `baseline_es_95: Decimal | None`, `pro_forma_es_95: Decimal | None`, `incremental_es_95: Decimal | None`, `baseline_free_cash: Decimal | None`, `pro_forma_free_cash_after_margin: Decimal | None`, `pro_forma_max_asset_notional_share: Decimal | None`, `pro_forma_max_asset_es_share: Decimal | None`, `worst_stress_pnl_delta: Decimal | None`, `marginal_greeks: Mapping[str, Decimal]`.
12. **`RankingWeightSpec`**: `weight_calibration_id: str`, `calibration_status: WeightCalibrationStatus`, `w_net_roc: Decimal`, `w_tail_es: Decimal`, `w_model_uncertainty: Decimal`, `w_liquidity_drag: Decimal`, `w_portfolio_es: Decimal` (validating $\sum w_i = 1$, $w_i \ge 0.05$).
13. **`StrategyScoreBreakdown`**: `weight_calibration_id: str`, `calibration_status: WeightCalibrationStatus`, `norm_net_roc: Decimal`, `norm_tail_es: Decimal`, `norm_model_uncertainty: Decimal`, `norm_liquidity_drag: Decimal`, `norm_portfolio_es: Decimal`, `composite_utility: Decimal`, `is_pareto_efficient: bool`, `weight_sensitivity_rank_spread: int`, `low_rank_separation: bool`.
14. **`StrategyExplanation`**: `selection_summary: str`, `supporting_evidence: tuple[str, ...]`, `key_assumptions: tuple[str, ...]`, `primary_risk_factors: tuple[str, ...]`, `invalidation_triggers: tuple[InvalidationTrigger, ...]`, `cost_and_liquidity_notes: tuple[str, ...]`, `epistemic_warnings: tuple[str, ...]`.
15. **`RankedStrategyEntry`**, **`StrategyRejectionRecord`**, **`StrategyExplanationReport`**, **`StrategyPipelineRequest`**, and **`StrategyPipelineResult`**:
    - `RankedStrategyEntry`: `candidate`, `evaluation`, `portfolio_impact`, `eligibility`, `score`, `recommendation_status: RecommendationStatus`, `selection_rank`, `overall_eligible_rank`, `selection_reason`.
    - `StrategyRejectionRecord`: `candidate_id`, `family`, `reason_code`, `detail`, `observed_value`, `threshold_value`.
    - `StrategyPipelineRequest` & `StrategyPipelineResult`: Typed request and tamper-resistant immutable result (`pipeline_id`, `as_of_utc`, `operating_mode`, `outcome_status`, `is_partial`, `market_context`, upstream artifact IDs/checksums, `recommendations`, `alternatives`, `rejections`, `explanation_report`, `data_availability`, `validation_report`, `stage_records`, `is_synthetic`, `empirical_validation_status`, `is_empirically_validated`, `research_only=True`, `live_trading_authorized=False`, `pipeline_checksum_sha256`).

### B. Configuration & Validation Result Models (`strategy/models.py`)

- **`StrategyFreshnessConfig`**: `underlying_staleness: StalenessPolicy`, `chain_staleness: StalenessPolicy`, `max_forecast_age_seconds: int`, `max_monitoring_age_seconds: int`, `require_regular_session_for_live: bool`, `require_two_sided_l1_for_live: bool`.
- **`StrategyGenerationConfig`**: `allowed_families`, `allow_undefined_risk`, `allow_conditional_horizon_strategies`, `strike_selection`, `expiry_selection`, `max_relative_bid_ask_spread`, `execution_policy`, `contract_quantity`, `available_capital_budget`, `existing_reserved_cash`, `max_risk_per_trade`, `max_candidates_per_family`, `max_generated_candidates`, `max_combinations_examined`.
- **`StrategyEvaluationConfig`**: `evaluation_horizon_days`, `allow_horizon_scaling`, `allow_theoretical_gbm_fallback`, `allow_empirical_historical_distribution`, `physical_tail_student_t_df`, `mc_paths`, `random_seed`, `include_long_itm_exercise_stt`, `physical_delivery_fee_rate`, `require_dividend_free_window`, `gap_spot_shocks_pct`, `gap_vol_shocks_rel`, `exit_freeze_policy`.
- **`PortfolioOverlayConfig`**: `preferred_risk_methodology`, `use_conservative_max_tail_risk`, `require_portfolio_assessment`, `min_free_cash_base`, `max_single_underlying_notional_share`, `max_single_underlying_es_share`, `max_portfolio_var_base`, `max_portfolio_es_base`, `max_incremental_var_base`, `max_incremental_es_base`, `max_portfolio_stress_loss_base`, `existing_reserved_cash_by_currency`, `margin_schedules_by_currency`, `existing_spread_groups`, `existing_csp_contract_ids`.
- **`StrategyRankingConfig`**: `weight_spec`, `calibration_evidence`, `top_k`, `select_only_pareto_efficient`, `min_expected_roc`, `min_pop_p`, `require_positive_15x_friction_ev`, `weight_perturbation_pct`.
- **`StrategyExplanationConfig` & `StrategyValidationConfig`**: Structured explanation caps and empirical validation thresholds (`min_sample_days=500`, `min_non_overlapping_cycles=60`, `min_oos_folds=4`, `min_dsr_probability=0.95`, `max_by_fdr_q=0.05`).
- **`StrategyEngineConfig`**: Composite frozen container grouping all 7 stage configs + `operating_mode`, `allow_partial_results`, `fail_on_ineligible_context`, and `require_empirical_validation`.
- **`StrategyValidationReport`**: `validation_id`, `strategy_family`, `operating_mode`, `dimension_assessments` (7 `ValidationDimension`s), `deflated_sharpe_probability`, `by_fdr_q_values`, `friction_sweep_result`, `spread_stress_results`, `var_backtest_result`, `es_calibration_result`, `regime_oos_reports`, `holdout_touched`, `verdict`, `empirical_status`, `report_checksum_sha256`.

### C. Error Hierarchy (`strategy/exceptions.py`)

`StrategyEngineError(OptionsLabError)` with fail-closed subclasses:
- `StrategyContextError`, `StrategyStaleDataError`, `StrategyDataProvenanceError`
- `StrategyEligibilityError`, `StrategyConstructionError`
- `StrategyEvaluationError`, `StrategyPortfolioError`
- `StrategyRankingError`, `StrategyValidationError`, `StrategyResourceLimitError`

---

## 7. Verified Public API Contracts (`strategy/`)

*(All 141 public symbols are re-exported lazily via `strategy/__init__.py`.)*

```python
build_market_context(...) -> tuple[MarketContextSnapshot, ChainQuoteUniverse | None]

generate_strategy_candidates(
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    *,
    generation_config: StrategyGenerationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    margin_registry: VersionedMarginScheduleRegistry,
) -> CandidateGenerationResult

evaluate_strategy_candidates(
    candidates_or_result: CandidateGenerationResult | Sequence[StrategyCandidateSpec],
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    *,
    evaluation_config: StrategyEvaluationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
) -> StrategyEvaluationBatchResult

assess_portfolio_compatibility_batch(
    candidates: Sequence[StrategyCandidateSpec],
    evaluations: Sequence[StrategyEvaluationMetrics],
    portfolio: Portfolio | None = None,
    portfolio_market_snapshot: PortfolioMarketSnapshot | None = None,
    overlay_config: PortfolioOverlayConfig | None = None,
    *,
    aligned_returns: AlignedFactorReturns | None = None,
    covariance_spec: CovarianceMatrixSpec | None = None,
    historical_var_config: PortfolioHistoricalVarConfig | None = None,
    parametric_var_config: PortfolioParametricVarConfig | None = None,
    monte_carlo_config: PortfolioMonteCarloConfig | None = None,
    stress_scenarios: StressScenarioSet | Sequence[PortfolioStressScenario] | None = None,
    margin_schedule: MarginScheduleConfig | VersionedMarginScheduleRegistry | None = None,
    contract_tenor_buckets: Mapping[str, str] | None = None,
    market_context: MarketContextSnapshot | None = None,
    candidate_assets: Mapping[str, UnderlyingAsset] | None = None,
    operating_mode: OperatingMode | None = None,
) -> PortfolioImpactBatchResult

rank_and_select_strategies(
    context: MarketContextSnapshot,
    candidates: CandidateGenerationResult | Sequence[StrategyCandidateSpec],
    evaluations: StrategyEvaluationBatchResult | Sequence[StrategyEvaluationMetrics],
    *,
    ranking_config: StrategyRankingConfig | None = None,
    portfolio_assessments: PortfolioImpactBatchResult | Sequence[PortfolioImpactAssessment] | None = None,
    prior_rejections: Sequence[StrategyRejectionRecord] = (),
) -> StrategyRankingAndSelectionResult

explain_ranking_and_selection(
    ranking_result: StrategyRankingAndSelectionResult,
    *,
    context: MarketContextSnapshot | None = None,
    config: StrategyExplanationConfig | None = None,
) -> StrategyExplanationReport

run_strategy_pipeline(request: StrategyPipelineRequest) -> StrategyPipelineResult

generate_strategy_recommendations(
    underlying_quote: UnderlyingQuote | HistoricalUnderlyingObservation,
    option_chain: OptionChainSnapshot | HistoricalOptionChainSnapshot | None,
    *,
    as_of_utc: datetime,
    risk_free_rate: Decimal | int | str,
    engine_config: StrategyEngineConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    margin_registry: VersionedMarginScheduleRegistry,
    ...,
) -> StrategyPipelineResult

assess_empirical_data_availability(...) -> RepositoryDataAvailabilityReport

validate_strategy_evidence(
    request: StrategyValidationRequest,
    *,
    raw_risk_series: AlignedRiskSeries | None = None,
    causal_view: CausalDataView | None = None,
) -> StrategyValidationReport
```

---

## 8. Phased Implementation Status (Stages 12.1 -> 12.8 Completed)

| Stage | Scope | Key Deliverables | Final Status |
|---|---|---|---|
| **12.1** | Architecture, math, data & validation design | 4 `docs/STRATEGY_*.md` + Phase 12.1 report | **Completed** |
| **12.2** | Domain models, enums, exceptions & Market Context Engine (A) | `strategy/{enums,exceptions,models,context}.py` | **Completed** |
| **12.3** | Strategy Universe (B) & Candidate Generator (C) | `strategy/{universe,generator}.py` | **Completed** |
| **12.4** | Evaluation Engine (D): Physical `P` vs `Q` + Execution Costs | `strategy/evaluator.py` | **Completed** |
| **12.5** | Portfolio Compatibility Engine (G) | `strategy/portfolio_overlay.py` | **Completed** |
| **12.6** | Invariant-Scaled Ranking & Pareto Selection (E) | `strategy/ranking.py` | **Completed** |
| **12.7** | Structured Explainer (F) & Empirical Validation Engine | `strategy/{explainer,validation}.py` | **Completed** |
| **12.8** | Unified Pipeline, Root Exports, `pyproject.toml`, Docs Sync & Closure | `strategy/{pipeline,__init__}.py`, `pyproject.toml`, Phase 12.8 tests & report | **Completed** |

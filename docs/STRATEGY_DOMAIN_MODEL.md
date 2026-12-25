# OptionsLab Phase 12 — Strategy Engine Domain Model

**Status:** Stage 12.2 Implemented  
**Package:** `strategy/` (`strategy.enums`, `strategy.exceptions`, `strategy.models`)  
**Safety Boundary:** Research-only analytical subsystem (`research_only = True`, `live_trading_authorized = False`); zero broker execution, order submission, or Phases 1–11 side effects.  
**Root Exports:** `strategy.__all__ == ()` — unified root package re-exports remain deferred until Stage 12.8 per `docs/STRATEGY_ENGINE_ARCHITECTURE.md`.

---

## 1. Architectural Invariants & Boundary Rules

1. **Strict Decimal & Timezone Discipline:**
   - All monetary prices, strikes, interest rates, multipliers, risk thresholds, and ranking weights use strict `Decimal` coercion (`coerce_strict_decimal`), rejecting binary `float`, `bool`, `NaN`, and `Infinity`.
   - Probabilistic / ML outputs from Phase 11 (`CalibratedForecastOutput`, `RegimeInferenceResult`) remain clearly isolated inside `ForecastDistributionInput` and `regime_result`; Phase 11 probabilities are never silently conflated with financial prices.
   - All timestamps are validated UTC-aware (`validate_utc_timestamp`). Canonical JSON serialization (`canonical_strategy_json_dumps`) rejects naive datetimes and `NaN`/`Infinity` (`allow_nan=False`), normalizes aware datetimes via `.astimezone(UTC).isoformat()`, and normalizes `Decimal("-0.0")` to `"0"`.

2. **Immutable Pydantic v2 Contracts (`frozen=True, extra="forbid"`):**
   - Nested dictionary mappings are wrapped in read-only `MappingProxyType` views.
   - Resource bounds prevent unbounded payloads:
     - `MAX_CHAIN_QUOTES_PER_UNIVERSE = 5_000`
     - `MAX_MODEL_PROVENANCE_ENTRIES = 32`
     - `MAX_STRATEGY_TEXT_LENGTH = 512`

3. **Weakest-Link Provenance Propagation:**
   - If any market quote, option chain, historical bar sequence, regime inference, forecast, prediction interval, model artifact manifest, validation report, or monitoring report carries `DataOrigin.SYNTHETIC`, synthetic source markers, or `is_synthetic* = True`, the enclosing `ModelProvenanceSummary`, `ProvenanceAttestation`, and `MarketContextSnapshot` inherit `is_synthetic = True` and `EpistemicOriginTag.SYNTHETIC_TEST`.
   - `OperatingMode.LIVE_ANALYTICAL` strictly raises `StrategyDataProvenanceError` if any synthetic input or dependency is present.

---

## 2. Exception Hierarchy (`strategy/exceptions.py`)

All Phase 12 exceptions derive from `StrategyEngineError(OptionsLabError)`:

- `StrategyValidationError(StrategyEngineError, ValueError)` — field/schema/invariant validation errors (inherits `ValueError` for Pydantic v2 compatibility while preserving `OptionsLabError` lineage).
- `StrategyContextError(StrategyEngineError)` — point-in-time market context causality or consistency violations.
- `StrategyStaleDataError(StrategyContextError)` — freshness threshold breaches when `fail_on_ineligible=True`.
- `StrategyDataProvenanceError(StrategyContextError)` — synthetic leakage in `LIVE_ANALYTICAL` mode, unverified empirical status claims, or conflicting model/origin metadata.
- `StrategyEligibilityError(StrategyEngineError)` — structural eligibility gate failures.
- `StrategyConstructionError(StrategyEngineError)` — invalid multi-leg candidate construction (Stages 12.3+).
- `StrategyEvaluationError(StrategyEngineError)` — strategy pricing/expected-value/risk evaluation failures (Stages 12.4+).
- `StrategyPortfolioError(StrategyEngineError)` — Phase 9 portfolio compatibility errors (Stage 12.5+).
- `StrategyRankingError(StrategyEngineError)` — ranking simplex, weight bounds, and calibration-mode invariant failures.
- `StrategyResourceLimitError(StrategyEngineError)` — payload or collection size breaches.

---

## 3. Canonical Enumerations (`strategy/enums.py`)

All 15 `StrEnum` types are exported in `strategy.enums.__all__`:

| Enumeration | Role |
| :--- | :--- |
| `OperatingMode` | `HISTORICAL_BACKTEST`, `SYNTHETIC_RESEARCH`, `LIVE_ANALYTICAL` |
| `StrategyFamily` | 17 canonical single- and multi-leg options strategy archetypes |
| `StrategySupportLevel` | Support classification across Phases 1–11 engines (`FULLY_SUPPORTED_SAME_EXPIRY`, `CONDITIONALLY_SUPPORTED_HORIZON_ONLY`, `UNSUPPORTED_REQUIRES_UNDERLYING_LEG`) |
| `PayoffRiskProfile` | Tail-loss structure (`DEFINED_RISK_DEBIT`, `DEFINED_RISK_CREDIT`, `ASYMMETRIC_LONG_OPTIONALITY`, `CASH_SECURED_DOWNSIDE`, `UNDEFINED_UPSIDE`, `UNDEFINED_TWO_SIDED_TAIL_EXPOSED`) |
| `MarketContextStatus` | `VALID_OBSERVED`, `VALID_SYNTHETIC_RESEARCH`, `DEGRADED_FALLBACK_ONLY`, `BLOCKED_STALE_DATA`, `BLOCKED_MISSING_CHAIN`, `BLOCKED_CAUSALITY`, `BLOCKED_SESSION_HALTED` |
| `EpistemicOriginTag` | `OBSERVED_L1`, `OBSERVED_EOD_SETTLEMENT`, `ML_CALIBRATED_EMPIRICAL`, `DERIVED_ANALYTICS`, `THEORETICAL_BSM`, `SYNTHETIC_TEST` |
| `PhysicalDistributionSource` | Forward (P) scenario construction mode |
| `LiquidityAssessmentStatus` | Execution liquidity gate classifications |
| `MarginAssessmentStatus` | Margin schedule resolution and budget statuses |
| `PortfolioCompatibilityStatus` | Phase 9 overlay compatibility verdicts |
| `RecommendationStatus` | Strictly analytical status (`RECOMMENDED_ANALYTICAL`, `ALTERNATIVE_ELIGIBLE`, `REJECTED_FILTERED`, `ABSTAINED_INSUFFICIENT_EVIDENCE`) |
| `RejectionReasonCode` | 21 machine-readable rejection reason codes |
| `TriggerComparisonOperator` | `LT`, `LE`, `GT`, `GE`, `OUTSIDE_RANGE`, `INSIDE_RANGE`, `EQUALS` |
| `WeightCalibrationStatus` | `EQUAL_WEIGHT_UNOPTIMIZED`, `WALK_FORWARD_CALIBRATED`, `SINGLE_RATIO_SORT` |
| `StrategyValidationVerdict` | Empirical walk-forward validation verdicts for strategy selection |

All enum validators (`_s_enum`) require strict exact enum membership or valid string coercion while rejecting foreign `Enum`/`StrEnum` subclasses.

---

## 4. Core Domain Models (`strategy/models.py`)

### 4.1 `StrategyFreshnessConfig`
- Holds separate `StalenessPolicy` objects (`underlying_staleness`, `chain_staleness`), `max_forecast_age_seconds` (default `86_400`, range `[1, 31_536_000]`), `max_monitoring_age_seconds` (default `604_800`, range `[1, 31_536_000]`), `require_regular_session_for_live` (`True`), and `require_two_sided_l1_for_live` (`True`).

### 4.2 `ModelProvenanceSummary` & `ProvenanceAttestation`
- `ModelProvenanceSummary` binds `target_key`, `model_id`, `version_id`, `lifecycle_state`, `is_synthetic_data`, `source_data_origins`, validation fields (`validation_report_id`, `validation_verdict`, `empirical_status`), monitoring fields (`monitoring_report_id`, `monitoring_status`, `monitoring_as_of_utc`), and `is_live_trading_authorized=False`.
  - Prevents synthetic models from claiming `ValidationVerdict.PASS` or `EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED`.
  - Enforces all-or-none pairing on monitoring report ID, status, and evaluation timestamp.
- `ProvenanceAttestation` enforces `observed_at_utc <= available_at_utc <= as_of_utc`, matches dictionary keys to `mod.target_key`, enforces bidirectional weakest-link synthetic inheritance, and requires non-empty healthy PASS models whenever claiming `EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED`.

### 4.3 `ChainContractQuote` & `ChainQuoteUniverse`
- `ChainContractQuote` bridges core `OptionContract`, optional `CanonicalInstrumentRecord` (`instrument_kind == InstrumentKind.OPTION`, matching key/type/strike/expiry/multiplier/currency), Phase 10 `HistoricalOptionQuote`, `HistoricalDataGrade`, `DataQualityStatus`, and optional `bsm_implied_vol` / `bsm_delta` (sign-checked: Calls in `[0, 1]`, Puts in `[-1, 0]`).
- `ChainQuoteUniverse` enforces `valuation_timestamp <= retrieved_at`, per-entry `available_at_utc <= retrieved_at` and `observation_timestamp_utc <= valuation_timestamp`, underlying asset/currency parity, duplicate contract rejection, canonical sorting by `(expiration_date, option_type.value, strike_price, contract_id)`, and lowercase 64-hex SHA-256 checksum validation (`universe_checksum_sha256`).

### 4.4 `ForecastDistributionInput` & `VolatilitySurfaceSummary`
- `ForecastDistributionInput` routes Phase 11 `CalibratedForecastOutput` inputs exclusively by `TargetUnit` (`direction_forecast` -> `BINARY_CLASS`; `return_forecast` -> `LOG_RETURN`; `volatility_forecast` -> `ANNUALIZED_VOLATILITY | LOG_VARIANCE | ANNUALIZED_VARIANCE`), requiring `ForecastStatus.VALID` and shared `canonical_instrument_id`.
- `VolatilitySurfaceSummary` pairs Call and Put Phase 6 `VolatilitySurface` and `VolatilitySkewResult` outputs with consistent ISO-4217 currency, `underlying_asset_id`, `spot_price`, aligned `valuation_timestamp`, ATM implied volatilities, 25-delta risk reversal, 20-day trailing historical volatility, and `iv_minus_hv_spread`.

### 4.5 Eligibility, Rejections, Invalidation Triggers, Ranking Weights & Snapshot
- `RecommendationEligibilityResult` locks `research_only = True`, `live_trading_authorized = False`, and blocks `is_eligible_for_recommendation_generation = True` whenever `rejection_reasons` are populated.
- `StrategyRejectionRecord` & `InvalidationTrigger` capture structured disqualifications and machine-checkable thesis-invalidation rules (`OUTSIDE_RANGE`/`INSIDE_RANGE` require `threshold_lower < threshold_upper`; single-threshold operators enforce `upper` XOR `lower`).
- `RankingWeightSpec` enforces simplex weights in `[0, 1]` summing to `1` (`<= 1e-9` tolerance) and mode-specific constraints (`EQUAL_WEIGHT_UNOPTIMIZED`: all `0.20`; `SINGLE_RATIO_SORT`: exactly one `1` and four `0`s; `WALK_FORWARD_CALIBRATED`: every weight `>= 0.05`) under `StrategyRankingError`.
- `MarketContextSnapshot` binds all normalized context state (`schema_version = "1.0.0"`, `context_id`, UTC timestamps, `operating_mode`, `underlying_asset`, `spot_price`, `risk_free_rate`, `session_status`, `underlying_quality_status`, `option_chain_digest_sha256`, `volatility_summary`, `regime_result`, `forecasts`, `context_status`, `eligibility`, `provenance`, `context_checksum_sha256`) and cross-validates causality, surface valuation timestamps, calibration cutoffs (including `provenance.calibration_end_utc`), synthetic segregation in `LIVE_ANALYTICAL`, and live-eligibility prerequisites.

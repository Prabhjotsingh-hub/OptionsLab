# OptionsLab Phase 12 — Market Context Engine (`strategy/context.py`)

**Entry Point:** `strategy.context.build_market_context(...) -> tuple[MarketContextSnapshot, ChainQuoteUniverse | None]`  
**Purpose:** Transform heterogeneous Phase 6, Phase 7, Phase 10, and Phase 11 inputs into a deterministic, causally verified, provenance-tagged point-in-time market context snapshot prior to strategy candidate generation.

---

## 1. Function Signature & Inputs

```python
build_market_context(
    underlying_quote: UnderlyingQuote | HistoricalUnderlyingObservation | None,
    option_chain: OptionChainSnapshot | HistoricalOptionChainSnapshot | None = None,
    *,
    as_of_utc: datetime,
    risk_free_rate: Decimal | int | str,
    freshness_config: StrategyFreshnessConfig,
    operating_mode: OperatingMode,
    underlying_asset: UnderlyingAsset | None = None,
    market_data_origin: DataOrigin | None = None,
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None = None,
    option_contracts: Mapping[str, OptionContract] | None = None,
    historical_contracts: Mapping[str, HistoricalOptionContract] | None = None,
    settlement_types_by_contract: Mapping[str, SettlementType] | None = None,
    regime_result: RegimeInferenceResult | None = None,
    forecast_outputs: Sequence[CalibratedForecastOutput] | None = None,
    model_versions: Mapping[str, ModelVersionRecord] | None = None,
    validation_reports: Mapping[str, ComprehensiveWalkForwardReport] | None = None,
    monitoring_reports: Mapping[str, MonitoringReport] | None = None,
    instrument_registry: InstrumentRegistry | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
    context_id: str | None = None,
    fail_on_ineligible: bool = False,
) -> tuple[MarketContextSnapshot, ChainQuoteUniverse | None]
```

---

## 2. Causality, Provenance & Session Gates

1. **Zero Wall-Clock Reads:** Every freshness and causality comparison is evaluated strictly relative to `as_of_utc` in integer microseconds (`_elapsed_us`), eliminating floating-point drift and non-deterministic clock calls.
2. **Underlying & Chain Causal Guards:**
   - Rejects `retrieved_at > as_of_utc`, `quote_timestamp > as_of_utc`, `available_at_utc > as_of_utc`, and `observation_timestamp_utc > as_of_utc`.
   - Enforces spot-price and asset consistency between `underlying_quote` and `OptionChainSnapshot.underlying_quote` / `HistoricalOptionChainSnapshot.underlying`.
   - Rejects synthetic source tokens (`MOCK`, `SYNTH`) even when an explicit `market_data_origin` attempts to assert `DataOrigin.OBSERVED`.
   - Validates `operating_mode == LIVE_ANALYTICAL` against synthetic leakage (`StrategyDataProvenanceError`), regular session requirements (`calendar.is_trading_day` & `calendar.session_status_at`), two-sided L1 `OBSERVED_L1` underlying and option quotes (`ZERO_LIQUIDITY_OR_EOD_ONLY`), and option-chain `valuation_timestamp` freshness (`STALE_MARKET_DATA`).
3. **Metadata Resolution for Historical Option Quotes:**
   - Resolves option contracts in order: `historical_contracts` -> `option_contracts` -> `instrument_registry` (`CanonicalInstrumentRecord`).
   - Enforces explicit `CanonicalInstrumentRecord.exercise_style` (never silently defaults to `ExerciseStyle.EUROPEAN`), checks `settlement_types_by_contract` conflicts, catches only `SymbolNotFoundError` in registry lookup, and verifies `canonical_record.instrument_key == contract.contract_id`.
   - Applies `closing_settlement_price` as `last_price` fallback via `_to_effective_market_quote` for EOD settlement rows and requires `bid > 0` (`ask >= bid`) before tagging `HistoricalDataGrade.GOLD`.

---

## 3. Quantitative Analytics Integration (Phases 4, 5, 6)

1. **Trailing 20-Day Historical Volatility (`_compute_trailing_hv`):**
   - Strictly enforces `BarInterval.ONE_DAY` across `HistoricalOHLCVSeries` and `HistoricalPriceBar` sequences (supporting `252`-day annualization accurately).
   - Enforces homogeneous close series within the 21-price trailing window (all `adjusted_close` or all raw `close`), rejecting mixed adjusted/unadjusted sequences with `StrategyContextError`.
   - Logs exclusion notes for non-`VALID` bars and explicit window truncation / partial-window notes; caps surfaced evidence notes (`<= 8` plus suppression count) so pathological bar inputs never overflow `model_evidence_notes`.
2. **Isolated Smile Solving, Volatility Surface & Greeks (`_enrich_surface_and_greeks`):**
   - Separates European Call and Put chains by `(option_type, expiration_date)` and passes `freshness_config.chain_staleness.allow_stale_quotes` into Phase 6 `build_volatility_smile`.
   - When a group smile raises `OptionsLabError` (e.g., `PricingCalculationError` from an arbitrage-violating outlier quote), isolates bad quotes individually via `_solve_group_smile_isolated` so valid strikes in that expiry survive with explicit exclusion warnings.
   - Preserves exact zero-volatility intrinsic boundary solves (`bsm_implied_vol == Decimal("0")`) with `bsm_delta = None` rather than discarding IV when BSM Greeks disallow `volatility == 0`.
   - Uses `calendar.session_bounds_utc(exp)` close UTC whenever a calendar is provided; on expiration day post-close (`valuation_ts >= exp_close`), treats the contract as expired rather than extrapolating time to `23:59:59 UTC`.
   - Aligns paired summary metrics (`call_skew`, `put_skew`, `atm_iv_call`, `atm_iv_put`, `matched_delta_risk_reversal_25d`) on the earliest common expiry when both Call and Put smiles exist (`None` for 25d RR on disjoint chains), guards ATM strikes within `<= 20%` of `spot_price`, and restricts 25-delta candidates to `(0, 0.5)` / `(-0.5, 0)` within `±0.15` of `0.25`.

---

## 4. Phase 11 ML Governance & Cryptographic Determinism

1. **Causal ML Cutoffs:** Rejects future `inference_timestamp_utc`, `available_at_utc`, `issue_timestamp_utc`, `feature_availability_cutoff_utc`, `training_cutoff_utc`, `label_availability_cutoff_utc`, `prediction_interval.calibration_end_utc`, `provenance.calibration_end_utc`, `monitoring.evaluation_as_of_utc`, and `monitoring.current_window_end_utc`.
2. **Strict Registry, Validation & Monitoring Gates:**
   - `_resolve_model_version` eliminates suffix matching, requires exact `version_id` or `model_config_snapshot.model_version` match, verifies `model_family`, `primary_artifact_id`, and `target_spec` (`target_id`, `unit`), and fails closed with `StrategyDataProvenanceError` if `model_versions` contains `model_id` without a matching version.
   - `_resolve_monitoring_report` selects the latest causal (`<= as_of_utc`) monitoring report by `(evaluation_as_of_utc, report_id)`, checks `max_monitoring_age_seconds`, treats `CRITICAL` and `UNAVAILABLE` identically for live blocking (`UNVALIDATED_ML_FORECAST`), and still enforces validation/monitoring checks even when `ModelVersionRecord` is omitted.
   - Direction (`BINARY_CLASS`) forecasts without `calibrated_probability` or non-direction forecasts without `point_prediction` are gated as `UNVALIDATED_ML_FORECAST`.
3. **Deterministic Context Status & SHA-256 Digests:**
   - Priority order for `context_status`:
     `BLOCKED_SESSION_HALTED` -> `BLOCKED_MISSING_CHAIN` -> `BLOCKED_STALE_DATA` -> `DEGRADED_FALLBACK_ONLY` -> `VALID_SYNTHETIC_RESEARCH` -> `VALID_OBSERVED`.
   - `universe_checksum_sha256` hashes full sorted chain entries (contract terms, quotes, settlements, timestamps, grades, qualities, BSM IVs, and deltas).
   - `context_checksum_sha256` hashes every material `MarketContextSnapshot` field (`schema_version`, `context_id`, UTC timestamps, mode, asset, spot, rate, session, quality, `option_chain_digest_sha256`, `volatility_summary`, `regime_result`, `forecasts`, `context_status`, `eligibility`, `provenance`).

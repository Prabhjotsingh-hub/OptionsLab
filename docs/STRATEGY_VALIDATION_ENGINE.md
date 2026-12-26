# OptionsLab Phase 12.7 — Strategy Validation Foundation & Counterfactual Stress Engine

## 1. Purpose, Empirical Honesty & Boundaries

`strategy/validation.py` implements the chronological, leakage-guarded empirical validation foundation and counterfactual L1 spread-widening simulator for Phase 12 strategy families.

- **Strict separation of assurance dimensions:** Every `StrategyValidationReport` assesses all 7 non-conflatable `ValidationDimension` categories independently:
  1. `MATHEMATICAL_CORRECTNESS`
  2. `SOFTWARE_IMPLEMENTATION`
  3. `HISTORICAL_EMPIRICAL_PERFORMANCE`
  4. `OUT_OF_SAMPLE_PREDICTIVE_VALIDITY`
  5. `STATISTICAL_RELIABILITY`
  6. `OPERATIONAL_READINESS`
  7. `REAL_WORLD_PROFITABILITY` (never marked `VERIFIED_PASSED` inside OptionsLab research software; always `UNAVAILABLE_EVIDENCE`)
- **Zero fabricated historical archives:** OptionsLab currently holds no live/observed historical NSE option-chain or daily OHLCV calibration database on disk (only test fixtures). Passing math, unit, integration, or synthetic harness tests yields `SYNTHETIC_FIXTURE_ONLY` or `INCONCLUSIVE_INSUFFICIENT_DATA`, never `EMPIRICALLY_VALIDATED` or `HISTORICAL_MARKET_DATA_EVALUATED`.
- **Stage 12.7 isolation:** `strategy/validation.py` relies purely on Python stdlib (including isolated 50-digit `ROUND_HALF_EVEN` `Decimal` contexts with `FloatOperation` trap), Pydantic v2 contracts, and Phase 10/11 modules (`backtesting/validation`, `backtesting/risk_validation`, `market_data/historical`, `ml`). It does not import `strategy.explainer`, `strategy.pipeline`, NumPy, SciPy, Pandas, or scikit-learn.

---

## 2. Public Contracts & Functions (`strategy/validation.py`)

### 2.1 `assess_empirical_data_availability(...) -> RepositoryDataAvailabilityReport`
- Inspects `HistoricalRepository` (`verify_integrity()`, `corrupt_record_count == 0`, `conflict_count == 0`), queries AND post-filters returned `HistoricalPriceBar` and `HistoricalOptionChainSnapshot` records strictly by `DataOrigin.OBSERVED` and `DataOrigin.EXCHANGE_SETTLEMENT`.
- Zeroes observed counts unconditionally whenever `DataOrigin.SYNTHETIC` is present or when caller-supplied counts lack repository verification and observed `data_origins` attestation.
- Evaluates `CalibrationEvidenceSpec` (`eval_partition_role == VALIDATION`, non-synthetic, `HISTORICAL_MARKET_DATA_EVALUATED`, `PASS`) and `ml_provenance` (`PROMOTED`, non-synthetic, `HISTORICAL_MARKET_DATA_EVALUATED`, `PASS`, healthy monitoring).

### 2.2 Counterfactual Layer A L1 Spread Widening
- **`build_spread_widened_chain_universe(chain_universe, *, spread_multiplier, tick_size=Decimal("0.05")) -> ChainQuoteUniverse`**
  - Short-circuits identically on `spread_multiplier == 1`.
  - Widens two-sided L1 spreads symmetrically around midpoint using per-contract `canonical_record.tick_size` (or fallback `tick_size`), snapping `bid` down (`ROUND_FLOOR`) and `ask` up (`ROUND_CEILING`) to exact tick multiples with dynamic `_tick_quantizer`, enforcing `bid >= eff_tick > 0` even on sub-paise ticks.
  - Clears stale `bsm_implied_vol` and `bsm_delta` whenever clamping shifts the midpoint.
  - Tags counterfactual quotes with `DataOrigin.SYNTHETIC` and recomputes `universe_checksum_sha256` using the canonical `strategy.context` schema.
- **`build_spread_widened_counterfactual(context, chain_universe, *, spread_multiplier, tick_size=Decimal("0.05")) -> tuple[MarketContextSnapshot, ChainQuoteUniverse]`**
  - Forbids `OperatingMode.LIVE_ANALYTICAL` (`StrategyDataProvenanceError`).
  - Short-circuits cleanly on `spread_multiplier == 1`.
  - Downgrades `VALID_OBSERVED` to `DEGRADED_FALLBACK_ONLY`, strips `OBSERVED_L1`/`OBSERVED_EOD_SETTLEMENT` tags, marks `provenance.is_synthetic=True`, disables live eligibility, and updates `option_chain_digest_sha256` and `context_checksum_sha256`.

### 2.3 `compute_centered_block_bootstrap_excess_pvalue(...) -> BenchmarkDifferentialResult`
- Validates `StrategyBenchmarkRole`, duplicate-free `date` alignment, strict `Decimal` coercion (`float`/`bool` rejected), and integer bounds (`mean_block_length >= 1`, `num_resamples >= 10`, `seed >= 0`).
- Computes Phase 10 `compute_block_bootstrap_ci(..., method=BootstrapMethod.CIRCULAR_FIXED)` and centered H0 (`mu_d == 0`) circular block-bootstrap one-sided p-value via shared `backtesting.validation._common.deterministic_u01_sequence` (`one_sided_p_value=None` when aligned sample size `< 20`).

### 2.4 `validate_strategy_evidence(request, *, raw_risk_series=None, causal_view=None) -> StrategyValidationReport`
- **Weakest-link provenance:** Propagates `is_synthetic` from `request`, `data_origins`, `epistemic_origins`, `ml_provenance`, and `calibration_evidence`; rejects `LIVE_ANALYTICAL` synthetic inputs immediately.
- **Temporal causality & leakage:** Enforces `cutoff_utc = expected_causal_cutoff_utc or as_of_utc` across `causal_clock_utc`, `causal_view` (`audit_causal_view_boundary`), all `TemporalObservation` timestamps (`observation`, `decision`, nullable `exit`, `label_available_at_utc`, `information_interval.end_utc`), and walk-forward fold `test_end_utc`. Invokes Phase 10 `validate_unique_chronological_observations` and `detect_validation_leakage`. Missing `walk_forward_schedule`, `observations`, or `leak_report` blocks `EMPIRICALLY_VALIDATED`.
- **Single-use holdout governance:** Verifies `LockedHoldoutReceipt.receipt_sha256` via `compute_validation_sha256`, state/count parity (`LOCKED == 0`, `EVALUATED == 1`), `dev_cutoff_utc <= holdout_start_utc`, alignment with `walk_forward_schedule.config.holdout_start_utc`, non-missing `holdout_net_return`, and positive holdout return.
- **Statistical & tail gates:** Reconciles `effective_trials = max(num_trials_tested, hist_trials)` for `compute_deflated_sharpe_ratio`, computes Benjamini-Yekutieli FDR (`MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE`) requiring both `B1_UNCONDITIONAL_RULE` and `B2_REGIME_HYSTERESIS_RULE` (`<= 0.05` for empirical runs), evaluates Phase 10.9 VaR & ES calibration (`evaluate_var_backtest`, `evaluate_es_calibration`), checks non-empty regime coverage, complete walk-forward `fold_oos_returns`, non-fragile `friction_sweep_result` (`>= 2` scenarios), and counterfactual L1 spread stress survival.
- **Tamper-resistant report signing:** Computes canonical `report_checksum_sha256` via `compute_strategy_validation_report_checksum`; `StrategyValidationReport` re-verifies the checksum plus cross-field anti-forgery invariants upon validation.

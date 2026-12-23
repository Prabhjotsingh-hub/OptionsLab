# OptionsLab Phase 11.4 Design Report — Causal Targets & Baseline Forecasting Models

- **Baseline Commit:** `5529b69cf04a4c1c630f6dc90eeb9600ce867263` (`feat(ml): implement causal market regime detection`)
- **Scope:** `ml/targets/` causal label construction (`T1`, `T2`, `T3`) and `ml/forecasting/` baseline forecasting models, evaluation metrics, and Phase 10.8 purged walk-forward benchmark comparison.
- **Preservation & Dependency Boundary:** Zero modifications to Phases 1–10 (`core/`, `market_data/`, `backtesting/`, `config/`, `app/`) and zero rewrites of Phase 11.2 (`ml/features/`) or Phase 11.3 (`ml/regimes/`). Pure `numpy>=1.26.0` `float64` numerical core without adding external ML dependencies (`scipy`, `scikit-learn`, `pandas`).

---

## 1. Implemented Package Architecture

```text
ml/
├── __init__.py                        # Re-exports Phase 11.2, 11.3, and Phase 11.4 APIs
├── targets/
│   ├── __init__.py                    # Sorted public exports
│   ├── enums.py                       # TargetFamily, TargetUnit, TargetObservationStatus, TargetSeriesStatus
│   ├── exceptions.py                  # TargetError, TargetValidationError, TargetCausalityError, TargetMissingDataError
│   ├── models.py                      # TargetDefinition, TargetSpecification, TargetCatalog, TargetObservation, TargetSeries
│   └── builder.py                     # build_target_series_from_bars, build_target_series_from_repository
└── forecasting/
    ├── __init__.py                    # Sorted public exports
    ├── enums.py                       # ForecastModelFamily, ForecastStatus, ForecastSeriesStatus, RegimeConditioningMode, ForecastEvaluationStatus
    ├── exceptions.py                  # ForecastError, ForecastValidationError, ForecastCausalityError, ForecastFitError, ForecastInferenceError, ForecastSchemaMismatchError, ForecastEvaluationError
    ├── provenance.py                  # compute_forecast_sha256, compute_forecast_dataset_fingerprint
    ├── models.py                      # AlignedTrainingSample, ForecastDataset, ForecastModelConfig, FittedForecastArtifact, ForecastOutput, ForecastSeries, ForecastMetricsSummary, FoldForecastEvaluation, BenchmarkComparisonResult
    ├── baselines.py                   # extract_valid_training_arrays, validate_inference_compatibility, naive fit/predict
    ├── volatility.py                  # EWMAVolatilityState, HV persistence, RiskMetrics EWMA, AR(1) volatility Ridge
    ├── linear.py                      # Centered Ridge, damped IRLS L2 Logistic Regression, Regime-Conditioned Ridge
    ├── evaluation.py                  # Task-specific OOS metrics (MAE, RMSE, Bias, Campbell-Thompson R2, QLIKE, Brier, Log-Loss, Balanced Accuracy, Regime-Stratified Metrics)
    └── pipeline.py                    # assemble_aligned_forecast_dataset, fit_forecast_model, predict_forecast_series, run_purged_walk_forward_forecast_comparison
```

---

## 2. Causal Target Contracts & Ground-Truth Feasibility (`ml/targets/`)

Every supervised label binds five strictly ordered UTC timestamps:

$$t_{\text{obs}} \le t_{\text{issue}} \le t_{\text{start}} < t_{\text{end}} \le t_{\text{label}}$$

Implemented canonical OHLCV targets (`DEFAULT_TARGET_CATALOG`, `v1.0.0`, all enforcing `execution_lag_bars >= 1`):
- **T1 (`FWD_LOG_RETURN`):** `fwd_log_ret_1p`, `fwd_log_ret_5p`, `fwd_log_ret_20p` ($\ln(P_{\text{end}} / P_{\text{start}})$).
- **T2 (`DIR_UP_DOWN`):** `fwd_dir_up_1p`, `fwd_dir_up_5p` ($1.0$ if $\ln(P_{\text{end}} / P_{\text{start}}) > \text{cost\_threshold}$ else $0.0$).
- **T3 (`FWD_REALIZED_VOL`):** `fwd_rv_ann_5p`, `fwd_rv_ann_20p` ($\sqrt{(A/H)\sum_{k=1}^{H} (\ln(P_k/P_{k-1}))^2}$), and `fwd_logvar_20p` ($\ln(\max(\widehat{RV}^2, \text{variance\_floor}))$).

Unimplementable option-chain/IV targets (`T4`/`T5`) remain intentionally deferred until multi-year option chain/L1 bid-ask history exists—zero synthetic chain labels are fabricated. Missing sessions (`HistoricalExchangeCalendar`), low-quality bars, non-positive prices, and capital-action boundaries (`SPLIT`, `REVERSE_SPLIT`, `BONUS`, `RIGHTS`, `MERGER`, `DEMERGER`) on unadjusted series either abstain explicitly (`ABSTAIN_ON_GAP`) or fail closed (`FAIL_CLOSED`).

---

## 3. Baseline Model Families (`ml/forecasting/`)

1. **Naive Benchmarks (`baselines.py`):**
   - `NAIVE_ZERO`, `NAIVE_HISTORICAL_MEAN`, `NAIVE_HISTORICAL_MEDIAN`, `NAIVE_PERSISTENCE` (reading an explicit `persistence_feature_id`), and `CLASSIFICATION_BASE_RATE`.
2. **Volatility Baselines (`volatility.py`):**
   - `HISTORICAL_VOL_PERSISTENCE` (projects trailing annualized volatility feature to target unit).
   - `EWMA_VOLATILITY` (RiskMetrics recursion $\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1-\lambda) r_t^2$, carrying immutable `EWMAVolatilityState` cleanly from training variance seed + optional burn-in vectors without hidden state).
   - `AR1_VOLATILITY` (centered Ridge over selected volatility features with optional training-only `ROBUST_MEDIAN_IQR` preprocessing).
3. **Linear & Regime-Conditioned Baselines (`linear.py`):**
   - `RIDGE_REGRESSION` (centered closed-form $(Z_c^T Z_c + \alpha I)^{-1} Z_c^T y_c$ with unpenalized intercept $\bar{y} - \bar{z}^T w$ and condition-number diagnostics).
   - `LOGISTIC_REGRESSION` (L2-regularized Newton-Raphson / IRLS with backtracking line search, gradient-norm tolerance stopping, single-class guard, and clipped probability emission).
   - `REGIME_CONDITIONED_RIDGE` (strictly forward-filtered regime probabilities only; backward-smoothed regimes rejected with `ForecastCausalityError`; fits unconditional fallback pooled Ridge + regime-specific weighted Ridge per `CanonicalRegimeLabel`, reverting automatically to pooled unconditional fallback when `effective_weight < min_regime_effective_weight` or `is_uncertain`).

---

## 4. Purged Walk-Forward & Honest Evaluation Integration

`run_purged_walk_forward_forecast_comparison` maps every `(FeatureVector, TargetObservation)` sample to Phase 10.8 `TemporalObservation` with `InformationInterval(start_utc=t_obs, end_utc=t_label)` so overlapping multi-day horizons (`H=5`, `H=20`) are automatically purged by `generate_walk_forward_folds`, double-guarded by `label_available_at_utc <= train_end_utc`, separated from locked holdout (`holdout_touched=False`), fitted strictly inside training partitions (including in-fold HMM & scaling), and evaluated on aligned OOS predictions via MAE, RMSE, Bias, Campbell-Thompson $R^2_{\text{OOS},0}$ / $R^2_{\text{OOS},\text{bench}}$ / $R^2_{\text{OOS},\text{train\_mean}}$, QLIKE, Brier Score, Log-Loss, Balanced Accuracy, and regime-stratified error slices.

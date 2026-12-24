# OptionsLab ML Forecasting & Market-Regime Intelligence Architecture

- **Document Status:** Phase 11.1 Spec; Phase 11.2 (`ml/features/`), Phase 11.3 (`ml/regimes/`), Phase 11.4 (`ml/targets/` & `ml/forecasting/` Baselines), Phase 11.5 (`ml/forecasting/` Trees, Kernel Ridge, Selection, Importance & Comparison), & Phase 11.6 (`ml/calibration/` Probability Calibration & Predictive Uncertainty) Implemented
- **Baseline Commit:** `21661fd379463a877882bd85f9401588f09e8931`, extended through Phase 11.5 (`9c4ae3a`) and Phase 11.6 (`ml/calibration/`).
- **Scope:** End-to-end architecture for `ml/` forecasting, market-regime detection, validation integration, model lifecycle governance, and fail-closed runtime inference boundaries.

---

## 1. Architectural Principles & Non-Negotiable Constraints

OptionsLab Phases 1–10 enforce strict mathematical determinism, `Decimal`-exact financial accounting, and zero lookahead causality across pricing, Greeks, volatility analytics, portfolio risk, market-data ingestion, and historical backtesting. Phase 11 extends the platform into supervised forecasting and unsupervised/filtered market-regime intelligence without weakening those guarantees.

Five architectural invariants govern all Phase 11 components:

1. **Strict Package & AST Boundary Isolation:**
   - Verified codebase invariant: `core/` uses pure Python + Pydantic v2 + `Decimal` (zero `numpy`/`scipy`/`pandas`), and `backtesting/**/*.py` is enforced by `tests/unit/test_backtesting_accounting.py::test_ast_purity_and_sorted_exports` to contain zero `float` literals and zero scientific Python (`numpy`/`scipy`/`pandas`) imports.
   - Therefore, Phase 11 functionality MUST reside in a new top-level package `ml/` completely decoupled from `core/`, `market_data/`, and `backtesting/`. Neither `core/` nor `backtesting/` may import from `ml/`.
2. **Causal Information-Set Discipline (`available_at_utc <= t_issue`):**
   - Historical feature extraction and label construction MUST read exclusively through Phase 10 `backtesting.events.CausalDataView` (`SimulationClock` + `available_at_utc <= clock_utc`) or verified immutable dataset snapshots (`market_data.historical.verify_dataset_snapshot`).
   - Live inference MUST enforce explicit staleness, session-state, and data-availability ceilings against wall-clock UTC time.
3. **Explicit Numerical Precision Boundary (`Decimal` vs. `float64`):**
   - Domain contracts, forecast timestamps, strike/spot references, portfolio notional weights, fee-adjusted target labels at accounting boundaries, and persisted prediction artifacts cross the `ml/` <-> `backtesting/` boundary as Pydantic v2 models using `Decimal` and UTC `datetime`.
   - Internal matrix algebra (covariance, SVD, ridge/logistic optimization, GBDT scoring, forward HMM filtering) inside `ml/regimes/`, `ml/forecasting/`, `ml/calibration/`, and `ml/validation/` uses IEEE-754 `float64` strictly encapsulated behind boundary adapters with explicit finiteness (`isfinite`), bounds, and NaN/Inf rejection checks before converting outputs back to bounded `Decimal` payloads.
4. **Baseline-First Scientific Discipline:**
   - Complex learners (gradient-boosted trees, regularized ensembles, or neural architectures) are prohibited from promotion unless they beat interpretable domain baselines (EWMA variance, naive persistence, zero-drift martingale, Ridge/Logistic regression, rule-based regime classifier) out-of-sample across purged walk-forward folds with statistically significant Deflated Sharpe / loss differentials.
5. **Fail-Closed Runtime Operation:**
   - Missing required features, stale market feeds, clock skew, uncalibrated probabilities, or out-of-distribution (`OOD`) feature vectors MUST return an explicit abstention / blocked prediction status (`ABSTAINED` / `BLOCKED_STALE_INPUT` / `BLOCKED_OOD`) and raise structured errors rather than falling back to silent zero imputation or unguarded predictions.

---

## 2. Target Top-Level Package Architecture (`ml/`)

Phase 11 organizes functionality into cleanly layered, single-responsibility subpackages inside `ml/`:

```text
OptionsLab/
├── core/                  # UNTOUCHED: Pure-Decimal pricing, Greeks, volatility, portfolio risk
├── market_data/           # UNTOUCHED (consumers only): Historical store, Bhavcopy parser, live adapters
├── backtesting/           # UNTOUCHED: CausalDataView, execution, 4-ledger accounting, validation, VaR/ES
├── config/                # Read-only configuration helpers (core behavior unchanged)
└── ml/                    # NEW TOP-LEVEL PACKAGE (Isolated optional [ml] dependency: numpy >= 1.26.0)
    ├── __init__.py        # Explicit public Phase 11.2–11.8 re-exports
    ├── features/          # Phase 11.2 causal feature contracts, calculators & pipeline (CausalDataView)
    ├── regimes/           # Phase 11.3 rule hysteresis, regularized GMM, causal forward-filtered HMM
    ├── targets/           # Phase 11.4 causal label builders (t_obs, t_issue, t_target_start, t_target_end, t_label_avail)
    ├── forecasting/       # Phase 11.4–11.5 baselines, trees, KRR, selection, importance & comparison
    ├── calibration/       # Phase 11.6 probability calibration, prediction intervals, coverage & disagreement
    ├── validation/        # Phase 11.7 unified walk-forward orchestrator, HAC DM/HLN, BY FDR, robustness & JSON reports
    ├── registry/          # Phase 11.8 atomic JSON registry, SHA-256 manifests, lineage DAG, reproducibility & governance
    └── monitoring/        # Phase 11.8 offline batch drift (PSI), data quality, label-gated perf/cal/unc & alerts
```

*(Note: Early Phase 11.1 placeholders such as `ml/contracts/`, `ml/models/`, `ml/training/`, and `ml/inference/` were consolidated during Phases 11.2–11.8 into the eight concrete subpackages listed above; live inference orchestration remains intentionally deferred.)*

### Module Dependency DAG (Acyclic Enforcement)

```text
backtesting.events (CausalDataView) ──┐
market_data.historical ───────────────┼──► ml/features & ml/targets ──► ml/regimes & ml/forecasting
core (validators/enums/exceptions) ───┘              │                         │
                                                     ▼                         ▼
backtesting.validation & risk_validation ◄─── ml/validation ◄────────── ml/calibration
                                                     │
                                                     ▼
                                               ml/registry ◄──► ml/monitoring
```

No arrow points back into `core/`, `market_data/`, `backtesting/`, `config/`, or `app/`.

---

## 3. Data Flow Architecture: Historical Research vs. Live Inference

To eliminate train-serve skew, both offline research and live inference invoke the exact same feature transformation specifications and schema validators, differing only in their causal data source:

### 3.1 Historical Research & Purged Walk-Forward Path

1. **Snapshot Verification:** Load immutable historical dataset via `market_data.historical.HistoricalRepository` (`SQLiteHistoricalStore` or `JsonlHistoricalStore`) and verify SHA-256 snapshot integrity via `verify_dataset_snapshot`.
2. **Causal Simulation Replay:** Drive `SimulationClock` over decision timestamps $t_{\text{issue}}$. Query `CausalDataView` (`get_price_bars`, `get_underlying_observations`, `get_option_quotes`, `get_option_chain_snapshots`, `get_instrument_versions`, `get_option_contracts`), guaranteeing every record satisfies `available_at_utc <= t_issue`.
3. **Point-in-Time Feature Extraction:** Compute deterministic feature vectors $x_t$ strictly from $[t_{\text{issue}} - W_{\max}, t_{\text{issue}}]$ using `ml/features/`. Pre-fit transforms (centering, scaling, winsorization, PCA if any) are NOT computed yet.
4. **Target Construction with Publication Lag:** Compute ground-truth targets $y_t$ from realized observations over $[t_{\text{target\_start}}, t_{\text{target\_end}}]$, recording exact `label_available_at_utc` for overlap purging and embargoing.
5. **Purged Walk-Forward & Nested Selection:** Wrap samples into `backtesting.validation.TemporalObservation` / `InformationInterval` and execute `generate_walk_forward_folds`, `apply_purging_and_embargo`, and `run_nested_walk_forward_selection`. Inside each training fold ONLY, fit winsorization bounds, scalers, model parameters, and probability calibrators.
6. **Locked Holdout Verification:** Evaluate final frozen candidate once via `HoldoutRegistry` (`create_holdout_specification`), generating signed validation reports before promotion.

### 3.2 Live Inference Path

1. **Market Data Retrieval:** Obtain normalized live underlying quotes / option chains via `market_data.service.MarketDataService` (with provider failover and staleness timestamps).
2. **Feature Materialization & Warmup Check:** Verify full trailing lookback window availability (no gaps exceeding calendar threshold) and verify feature timestamp `feature_available_at_utc <= t_issue`.
3. **Runtime Safety Gates:**
   - **Schema & Hash Check:** Assert feature names, order, units, and transform hash match the promoted artifact's `FeatureSchemaManifest`.
   - **Staleness & Market-State Gate:** Check `t_issue - underlying_quote_ts <= max_quote_staleness` and NSE session calendar state.
   - **OOD / Drift Gate:** Evaluate feature Mahalanobis/marginal z-score bounds against training-fold distribution; flag `OOD_WARNING` or `BLOCKED_OOD` when severity crosses hard threshold.
4. **Model Scoring & Calibration Verification:** Execute loaded frozen artifact (ensemble / calibrated classifier / filtered HMM step), producing `ForecastEnvelope` with prediction status (`VALID`, `ABSTAINED`, `DEGRADED`, `BLOCKED_*`), calibrated uncertainty intervals, and signed provenance IDs.

---

## 4. Boundary Precision & Type Safety Contract

| Boundary / Layer | Numeric Type | Rounding / Validation Policy | Purpose |
| :--- | :--- | :--- | :--- |
| `core/`, `backtesting/` inputs/outputs | `Decimal` | Context-isolated `ROUND_HALF_EVEN` / exact accounting precision | Financial prices, strikes, IVs, portfolio PnL, VaR/ES labels |
| `ml/features/`, `ml/targets/` interfaces | `Decimal` (money/rates/timestamps) & bounded `float` or `Decimal` metrics | Finite-only check (`allow_nan=False`), explicit timezone-aware UTC `datetime` | Reproducible persistence, API validation, serialization |
| `ml/features/` intermediate computation | `Decimal` for exact returns/ratios & `core.volatility`; `float64` inside array assembly | Log-domain guards (`price > 0`, variance floor $\epsilon = 10^{-16}$), zero silent coercion | Exact compatibility with `core.volatility` and numerical linear algebra |
| `ml/forecasting/`, `ml/regimes/` compute kernels | `numpy.float64` | Strictly finite checks (`np.all(np.isfinite(...))`); deterministic seeded PRNG (`Generator(PCG64(seed))`) | Optimization stability, covariance decompositions, HMM forward pass |
| `ml/forecasting/` / `ml/calibration/` emitted predictions | `Decimal` (via explicit `.point_prediction_decimal()` / `.calibrated_probability_decimal()` adapters) & bounded finite `float64` | Quantized only for display; raw full-precision JSON persisted in registry manifests | Deterministic replay & downstream risk consumption |

Rule: **Never convert `float` back into `Decimal` via raw `Decimal(float_val)`**, which preserves IEEE-754 binary approximation tails. Always convert via validated finite decimal string quantization:
- Probabilities and normalized scores: format finite `float64` at `1e-8` precision (`Decimal(f"{x:.8f}")`), clamping `[0, 1]` and normalizing simplex vectors (e.g., regime posteriors) in `Decimal` onto residual/highest-mass entry so exact sum equals `Decimal("1.00000000")`.
- Continuous volatility / return / price forecasts: format finite `float64` via explicit scale (`Decimal("1e-8")` for returns/vols, tick-aligned quantization when passing to execution simulators).
- Multi-thread determinism: require `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` during training/validation runs alongside fixed `Generator(PCG64(seed))` instances.

---

## 5. Minimal Optional Dependency Strategy

Inspected `pyproject.toml` runtime dependencies currently contain ONLY: `httpx`, `protobuf`, `pydantic`, `pydantic-settings`, `streamlit`, `websockets`. Keeping the core trading, pricing, risk, and backtesting runtime lightweight and pure is an explicit strength of OptionsLab.

Accordingly, ML dependencies MUST be placed in an optional extra `[project.optional-dependencies] ml = [...]` and never imported at top level in `core/`, `market_data/`, `backtesting/`, or `config/`.

### Implemented Library Strategy

Inspected `pyproject.toml` keeps runtime dependencies lightweight (`httpx`, `protobuf`, `pydantic`, `pydantic-settings`, `streamlit`, `websockets`) and defines `[project.optional-dependencies] ml = ["numpy>=1.26.0"]` ONLY. All ML algorithms in `ml/` (Ridge, Logistic IRLS, CART/RF/ExtraTrees/GBDT, RBF Kernel Ridge, GMM/HMM, Platt/Isotonic/Conformal, Student-t Simpson quadrature & HAC DM) are implemented deterministically in **pure Python 3.12 + NumPy** (`scipy`, `scikit-learn`, `pandas`, `torch`, `lightgbm`, `xgboost`, and `pickle` remain unused and forbidden by AST boundary tests).

| Library | Implemented Status in Phase 11 | Role in Phase 11 | Justification & Risk Assessment |
| :--- | :--- | :--- | :--- |
| **`numpy`** (`>=1.26.0`) | **Installed (`[ml]` extra)** | Vectorized array ops, Cholesky/SVD/eigen decompositions, Ridge/KRR linear solves, CART splits, EM/forward HMM | Minimal transitive footprint; deterministic `float64` with explicit `PCG64` seeding and `np.errstate` traps. |
| **`scipy` / `scikit-learn`** | **Not Used (Omitted cleanly)** | Replaced by deterministic pure-Python + NumPy implementations | Eliminates external estimator serialization (`pickle`/version skew), global RNG side effects, and extra wheel dependencies. |
| **`pandas`** | **Forbidden in `ml/`** | N/A | Avoids silent index alignment bugs, naive timestamps, and object coercion. Uses Pydantic v2 + NumPy arrays exclusively. |
| **`lightgbm` / `xgboost` / `torch`** | **Deferred / Rejected** | N/A | Heavy compiled/GPU wheels and small-sample overfitting risk on daily NSE datasets. |

---

## 6. Model Lifecycle Governance & Reproducibility State Machine

Implemented in `ml/registry/`, every registered model version progresses through a strict 9-state governed lifecycle (`ModelLifecycleState`, see [ML_MODEL_REGISTRY.md](ML_MODEL_REGISTRY.md)):

```text
REGISTERED -> TRAINED -> VALIDATION_PENDING -> VALIDATED -> CANDIDATE -> PROMOTED <-> SUSPENDED -> RETIRED
                                                                 \           \-> RETIRED
                                                                  \-> REJECTED (terminal)
```

Every persisted registry store under a validated local `root_dir` (`LocalFileRegistryStorage`) writes canonical UTF-8 JSON (never `pickle`) across `models/`, `runs/`, `versions/`, `lineage/` (including SHA-256 verified lineage graphs), and `artifacts/` (`ArtifactManifest` with byte length, schema version, and `content_sha256` checked prior to deserialization). `PROMOTED` represents internal research/staging registry promotion ONLY (`ModelVersionRecord.is_live_trading_authorized = False` permanently).

## 7. Runtime Fail-Closed Inference & Operational Deferral Note

Phase 11 delivers offline deterministic calibration, uncertainty, validation, local registry governance (`ml/registry/`), and offline batch monitoring (`ml/monitoring/`). A dedicated live runtime scoring service (`ml/inference/` with runtime `AppSettings` kill switches and streaming quote staleness triggers) is **not yet implemented** and remains deferred beyond Phase 11; live trading authorization remains permanently disabled (`is_live_trading_authorized = False`).

---

## 8. Integration Points with Existing OptionsLab Subsystems

| Existing Subsystem | Integration Contract | Direction | Constraints |
| :--- | :--- | :--- | :--- |
| `backtesting/events/causal_view.py` | Query `CausalDataView.get_price_bars`, `get_underlying_observations`, `get_option_quotes`, `get_option_chain_snapshots`, `get_instrument_versions`, `get_option_contracts` | `ml` calls `backtesting` | Read-only. Never access raw `HistoricalRepository` directly during backtesting or training loops. |
| `core/volatility.py` | Call `calculate_historical_volatility`, `calculate_rolling_historical_volatility`, `calculate_implied_volatility`, `build_volatility_smile`, `calculate_volatility_skew`, `build_volatility_surface` | `ml` calls `core` | Pass explicit `Decimal` inputs and exact `valuation_timestamp`; tag Bhavcopy-derived IV as `SYNTHETIC_THEORETICAL` / reconstructed. |
| `backtesting/validation/` | Call `generate_walk_forward_folds`, `apply_purging_and_embargo`, `detect_validation_leakage`, `audit_causal_view_boundary`, `run_controlled_parameter_selection`, `run_nested_walk_forward_selection`, `HoldoutRegistry`, `compute_deflated_sharpe_ratio`, `compute_benjamini_hochberg_fdr`, `compute_block_bootstrap_ci` | `ml` calls `backtesting` | Translate ML timestamps (`t_issue`, `label_available_at_utc`) into `InformationInterval` / `TemporalObservation`. |
| `backtesting/risk_validation/` | Call `evaluate_var_backtest`, `evaluate_es_calibration`, `compare_risk_models` via `RiskForecastRecord` & `RealizedLossRecord` | `ml` calls `backtesting` | ML volatility/quantile forecasts evaluated under Basel traffic-light, Kupiec POF, Christoffersen independence, and Acerbi-Szekely ES calibration tests. |
| `market_data/historical/` | Call `SQLiteHistoricalStore`, `JsonlHistoricalStore`, `parse_nse_bhavcopy_*`, `verify_dataset_snapshot` | `ml` calls `market_data` | Offline dataset assembly & ingestion only; never query inside causal replay loops directly. |
| `ml/validation/` | Call `run_comprehensive_walk_forward_validation`, `run_controlled_robustness_analysis`, `compute_diebold_mariano_test`, `apply_multiple_comparison_control` | Orchestrates Phases 11.2–11.6 + `backtesting.validation` | Enforces 5-partition walk-forward splits, benchmark equivalence, HAC DM + BY FDR, and SHA-256 JSON reports ([ML_WALK_FORWARD_VALIDATION.md](ML_WALK_FORWARD_VALIDATION.md)). |
| `ml/registry/` | Call `open_local_model_registry`, `ModelRegistry`, `LocalFileRegistryStorage` | Manages Phases 11.3–11.7 artifacts & versions | Atomic root-confined storage, SHA-256 manifests, DAG lineage, synthetic-promotion blocks & tiered reproducibility ([ML_MODEL_REGISTRY.md](ML_MODEL_REGISTRY.md), [ML_REPRODUCIBILITY.md](ML_REPRODUCIBILITY.md)). |
| `ml/monitoring/` | Call `create_monitoring_baseline`, `run_offline_monitoring`, `query_monitoring_alerts` | Offline batch diagnostics over Phase 11 outputs | Label-availability-gated performance/calibration/uncertainty + zero-bin smoothed PSI; alerts never mutate lifecycle state ([ML_MODEL_MONITORING.md](ML_MODEL_MONITORING.md)). |
| `config/settings.py` | Optional `ml_*` frozen configuration fields (Stage 11.2+) | `ml` reads `config` | Keep `ml_inference_enabled=False` default so existing runtime behavior is 100% preserved. |

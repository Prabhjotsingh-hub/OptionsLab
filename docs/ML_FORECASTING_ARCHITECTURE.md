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
   - Internal matrix algebra (covariance, SVD, ridge/logistic optimization, GBDT scoring, forward HMM filtering) inside `ml/models/`, `ml/regimes/`, `ml/training/`, and `ml/inference/` uses IEEE-754 `float64` strictly encapsulated behind boundary adapters with explicit finiteness (`isfinite`), bounds, and NaN/Inf rejection checks before converting outputs back to bounded `Decimal` payloads.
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
├── config/                # Future Stage 11.2+: Optional MlSettings sub-config in AppSettings
└── ml/                    # NEW TOP-LEVEL PACKAGE (Isolated optional dependencies)
    ├── __init__.py
    ├── contracts/         # Frozen Pydantic v2 models, enums, exceptions, Decimal/float64 boundary schemas
    ├── targets/           # Causal label builders (t_obs, t_issue, t_target_start, t_target_end, t_label_avail)
    ├── features/          # Point-in-time causal feature builders consuming CausalDataView + core.volatility
    ├── regimes/           # Rule-based baseline, GMM, strictly causal filtered HMM, regime diagnostics
    ├── forecasting/       # Phase 11.4-11.5 baselines, trees, KRR, selection, importance & comparison
    ├── calibration/       # Phase 11.6 probability calibration, prediction intervals, coverage & disagreement
    ├── models/            # Baseline & regularized learners (Martingale, EWMA, Ridge/Logistic, GBDT wrappers)
    ├── training/          # In-fold preprocessor fitting (scalers, winsorizers, calibrators) & training orchestration
    ├── validation/        # Adapter bridging ml/ experiments to backtesting.validation & backtesting.risk_validation
    ├── registry/          # Artifact hashing, lineage metadata, schema versioning, promotion state machine
    └── inference/         # Fail-closed batch & live inference engine, staleness/OOD gates, abstention policy
```

### Module Dependency DAG (Acyclic Enforcement)

```text
backtesting.events (CausalDataView) ──┐
market_data.historical ───────────────┼──► ml/features & ml/targets ──► ml/training & ml/regimes
core.volatility & core.models ────────┘              │                         │
                                                     ▼                         ▼
backtesting.validation & risk_validation ◄─── ml/validation ◄────────── ml/models
                                                     │
                                                     ▼
                                               ml/registry ──► ml/inference ──► (Consumer: app / strategy research)
```

No arrow points back into `core/`, `market_data/`, or `backtesting/`.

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
| `ml/contracts/` schemas | `Decimal` (money/rates/timestamps) & bounded `float` or `Decimal` metrics | Finite-only check (`allow_nan=False`), explicit timezone-aware UTC `datetime` | Reproducible persistence, API validation, serialization |
| `ml/features/` intermediate computation | `Decimal` for exact returns/ratios & `core.volatility`; `float64` inside array assembly | Log-domain guards (`price > 0`, variance floor $\epsilon = 10^{-16}$), zero silent coercion | Exact compatibility with `core.volatility` and numerical linear algebra |
| `ml/models/`, `ml/regimes/` compute kernels | `numpy.float64` | Strictly finite checks (`np.all(np.isfinite(...))`); deterministic seeded PRNG (`Generator(PCG64(seed))`) | Optimization stability, covariance decompositions, HMM forward pass |
| `ml/inference/` emitted predictions | `Decimal` (for price/vol/VaR/prob outputs) + provenance strings | Quantized only for display; raw full-precision persisted in JSONL/artifact receipt | Deterministic replay & downstream risk consumption |

Rule: **Never convert `float` back into `Decimal` via raw `Decimal(float_val)`**, which preserves IEEE-754 binary approximation tails. Always convert via validated finite decimal string quantization:
- Probabilities and normalized scores: format finite `float64` at `1e-8` precision (`Decimal(f"{x:.8f}")`), clamping `[0, 1]` and normalizing simplex vectors (e.g., regime posteriors) in `Decimal` onto residual/highest-mass entry so exact sum equals `Decimal("1.00000000")`.
- Continuous volatility / return / price forecasts: format finite `float64` via explicit scale (`Decimal("1e-8")` for returns/vols, tick-aligned quantization when passing to execution simulators).
- Multi-thread determinism: require `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` during training/validation runs alongside fixed `Generator(PCG64(seed))` instances.

---

## 5. Minimal Optional Dependency Strategy

Inspected `pyproject.toml` runtime dependencies currently contain ONLY: `httpx`, `protobuf`, `pydantic`, `pydantic-settings`, `streamlit`, `websockets`. Keeping the core trading, pricing, risk, and backtesting runtime lightweight and pure is an explicit strength of OptionsLab.

Accordingly, ML dependencies MUST be placed in an optional extra `[project.optional-dependencies] ml = [...]` and never imported at top level in `core/`, `market_data/`, `backtesting/`, or `config/`.

### Candidate Library Assessment

| Library | Recommended Inclusion | Role in Phase 11 | Justification & Risk Assessment |
| :--- | :--- | :--- | :--- |
| **`numpy`** | **Yes (Stage 11.2+ `[ml]` extra)** | Vectorized array ops, Cholesky/SVD/eigen decompositions, Ridge closed-form, forward HMM recursion | Indispensable for matrix math and numerical linear algebra; minimal transitive footprint; strictly deterministic when `float64` + single-thread BLAS controls are applied. |
| **`scipy`** | **Yes (Stage 11.3+ `[ml]` extra)** | Constrained L-BFGS-B optimization, statistical tests (KS, Kupiec/Christoffersen helpers, logit/isotonic optimization), special functions | Standard numerical optimization & statistics; avoids hand-rolling unstable optimizers; strictly confined to `ml/`. |
| **`scikit-learn`** | **Yes (Stage 11.3+ `[ml]` extra)** | Baseline `Ridge`, `LogisticRegression`, `HistGradientBoosting*`, `GaussianMixture`, `IsotonicRegression`, `Pipeline` interfaces | Mature, audited implementations of generalized linear models, tree boosting, GMMs, and probability calibration without C++ compiler fragile wheels. |
| **`pandas`** | **No (Avoid in `ml/` production paths)** | N/A (optionally allowed in offline exploratory notebooks only) | Hidden index alignment bugs, silent `NaN`/`None` object coercion, timezone-naive `Timestamp` traps, and heavy memory overhead make `pandas` high-risk for causal financial pipelines. Strict Pydantic records + typed `numpy` structured/2D arrays with explicit column manifests are safer. |
| **`lightgbm` / `xgboost`** | **Deferred (Optional `[ml-gbdt]` extra in Stage 11.5+)** | Non-linear tabular GBDT challengers beyond `HistGradientBoosting` | Only justified if tabular datasets grow beyond ~50k independent causal samples AND simpler baselines fail to capture interaction structure. OpenMP multithreading introduces non-determinism unless `n_jobs=1` / `deterministic=True` is enforced. |
| **`torch` (PyTorch)** | **Deferred / Rejected for Initial Phase 11** | Deep sequence / neural vol-surface models | Multi-hundred-MB wheel, GPU/CPU nondeterminism risks, and extreme overfitting risk on small Indian EOD derivative sample sizes ($N \approx 1,000$–$2,500$ daily observations). Re-evaluate ONLY when multi-year high-frequency option order-book data (>1M rows) is available and tree baselines saturate. |

---

## 6. Model Lifecycle Governance & Reproducibility State Machine

Every trained artifact passes through five strictly gated states tracked in `ml/registry/`:

```text
[RESEARCH] ──(Walk-Forward Gate + Calibration Gate)──► [CANDIDATE]
    ▲                                                       │
    │ (Reject / Retire)              (Multi-Hypothesis FDR + Holdout Gate)
    │                                                       ▼
[RETIRED] ◄──(Drift / Perf Breach / Manual Override)── [VALIDATED]
    ▲                                                       │
    │                                   (Human Sign-Off + Shadow Replay)
    └───────────────────────────────────────────────── [PRODUCTION]
```

### Mandatory Artifact Provenance Bundle

Every persisted model directory (`<ml_artifact_root>/<model_family>/<artifact_id>/`, configured via future `AppSettings.ml_artifact_root` pointing to a git-ignored runtime directory such as `var/ml_artifacts/`) MUST contain immutable SHA-256 verified files:

1. `manifest.json`: `model_id`, `target_id`, `lifecycle_state`, `code_git_commit`, `python_version`, `package_versions` (`numpy`/`scipy`/`sklearn`), `random_seed`, `created_at_utc`.
2. `feature_schema.json`: Exact ordered feature list, lookback windows, units, dtype, `null_policy`, expected min/max/quantile reference statistics from training folds ONLY.
3. `dataset_snapshot_receipt.json`: Dataset snapshot SHA-256 from `market_data.historical.verify_dataset_snapshot`, date range, symbol universe, `HoldoutRegistry` specification ID.
4. `validation_report.json`: Complete per-fold metrics, calibration curves, Deflated Sharpe Ratio, Benjamini-Hochberg adjusted p-values, block-bootstrap confidence intervals, and holdout test receipt (post-unlock only).
5. `weights_or_model.bin` + `SHA256SUMS`: Serialized model parameters with explicit deserialization verification (NO unauthenticated `pickle` of arbitrary classes without SHA-256 + restricted class allowlist; prefer JSON/NPZ/ONNX-free deterministic weight dicts for linear/EWMA/HMM/GMM models where possible, or HMAC/SHA-256 verified artifacts for scikit-learn estimators).

---

## 7. Runtime Fail-Closed Inference & Operational Controls

Runtime inference in `ml/inference/` operates under a **Fail-Closed Guarantee**: OptionsLab NEVER emits a numeric forecast disguised as valid when prerequisites fail.

1. **Input Integrity Gate:**
   - Reject missing feature keys, extra unmanifested features, `NaN`, `±Inf`, non-UTC timestamps, or negative prices/volumes before touching the model kernel.
2. **Temporal Causality & Staleness Gate:**
   - Verify `feature_available_at_utc <= prediction_timestamp_utc`.
   - Enforce horizon-specific maximum quote/bar age (e.g., EOD model requires latest settled bar within 1 trading session; intraday model rejects quotes older than configured $\Delta_{\text{stale}}$, e.g., 120 seconds).
   - Verify market session state via `HistoricalExchangeCalendar` / live trading-session status (block intraday forecasts during pre-open auction uncertainty or halted circuit breakers unless explicitly modeled).
3. **Out-of-Distribution (OOD) & Regime Entropy Gate:**
   - Track feature Mahalanobis distance $D_M(x)$ (regularized against training covariance) and per-feature robust z-score $|x_j - \text{med}_j| / (1.4826 \cdot \text{MAD}_j)$.
   - Mild OOD ($z \in (4, 8]$): emit `DEGRADED_LOW_CONFIDENCE` flag + widened prediction intervals.
   - Severe OOD ($z > 8$ or $D_M^2 > \chi^2_{p, 0.9999}$): **Abstain** (`BLOCKED_SEVERE_OOD`).
4. **Shadow Mode & Kill Switch:**
   - New `VALIDATED` models must run in `SHADOW` mode (logged alongside baseline predictions without affecting position sizing or risk limits) before promotion to `PRODUCTION`.
   - Configurable feature flag in `AppSettings` (`ML_INFERENCE_ENABLED: bool = False` by default; explicit `ML_KILL_SWITCH_ACTIVE` flag forces instant fallback to deterministic quantitative baselines / `ABSTAINED`).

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

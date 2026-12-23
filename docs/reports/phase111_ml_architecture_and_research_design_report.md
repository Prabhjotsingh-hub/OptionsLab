# OptionsLab Phase 11.1 Report — ML Forecasting & Market-Regime Intelligence Architecture

- **Baseline Commit:** `21661fd379463a877882bd85f9401588f09e8931` (`feat(backtesting): complete Phase 10 integration and validation`)
- **Scope:** Design & Research Only — zero production Python edits, zero new dependencies installed, zero trained models.
- **Deliverables:**
- `docs/ML_FORECASTING_ARCHITECTURE.md`
- `docs/ML_DATA_AND_FEATURE_REQUIREMENTS.md`
- `docs/ML_VALIDATION_METHODOLOGY.md`
- `docs/MARKET_REGIME_RESEARCH_DESIGN.md`
- `docs/reports/phase111_ml_architecture_and_research_design_report.md` (this report)

---

## 1. Executive Summary

Phase 11.1 establishes a rigorous, leakage-resistant architecture for extending OptionsLab with supervised forecasting and causal market-regime intelligence while preserving Phases 1–10's strict `Decimal`-exact financial accounting and AST purity guarantees.

Key architectural outcomes:
1. **`ml/` Top-Level Boundary:** Enforced outside both `core/` and `backtesting/` so `tests/unit/test_backtesting_accounting.py::test_ast_purity_and_sorted_exports` remains untouched and existing runtime installations stay free of scientific libraries (`numpy`/`scipy`/`scikit-learn` isolated under `[project.optional-dependencies] ml`).
2. **Maximum Phase 10 Reuse:** All time-series splits, purging, embargoing, nested selection, holdout locks, multiple-testing corrections (`compute_deflated_sharpe_ratio`, `compute_benjamini_hochberg_fdr`, `compute_block_bootstrap_ci`), causal queries (`CausalDataView`), and VaR/ES calibration tests (`backtesting.risk_validation`) are reused directly.
3. **Honest Data Reality:** Underlying EOD/intraday OHLCV forecasting (forward returns, realized volatility, rule/filtered HMM price-vol regimes) is structurally supported once multi-year underlying history is ingested, whereas historical L1 bid-ask spread models, tick microstructure, macro cross-asset regimes, and synchronous intraday IV surfaces remain explicitly gated on external historical feeds.
4. **Baseline-First & Strictly Causal Regimes:** Complex learners must beat transparent quantitative benchmarks (`EWMA(0.94)`, zero-return martingale, Ridge/Logistic, rule-based regime hysteresis) out-of-sample; HMM regimes permit forward filtering $P(S_t \mid y_{1:t})$ ONLY and ban forward-backward smoothing $P(S_t \mid y_{1:T})$ from features or predictions.

---

## 2. Verified Repository Baseline & Existing Infrastructure Audit

Verified directly against repository commit `21661fd379463a877882bd85f9401588f09e8931` on `master` (clean working tree, synchronized with `origin/main`):
- **Dependencies (`pyproject.toml`):** Python `>=3.12`; runtime dependencies strictly `httpx`, `protobuf`, `pydantic`, `pydantic-settings`, `streamlit`, `websockets`; dev dependencies `mypy` (`strict=true` + `pydantic.mypy`), `pytest`, `pytest-cov`, `ruff`. No `ml/` directory and no scientific/ML libraries exist today.
- **Configuration (`config/settings.py`):** Frozen `AppSettings` (`env_prefix="OPTIONSLAB_"`, `SecretStr` secrets); currently has no `ml_*` fields.
- **Core Purity (`core/volatility.py`):** Pure `Decimal` BSM IV solver, HV/rolling HV, smile, skew, and surface builders; zero `numpy`/`pandas`/`float` imports.
- **Backtesting Causality (`backtesting/events/causal_view.py`):** Read-only `CausalDataView` (`get_price_bars`, `get_underlying_observations`, `get_option_quotes`, `get_option_chain_snapshots`, `get_instrument_versions`, `get_option_contracts`) enforcing `available_at_utc <= clock_utc` via `CausalLeakageError`.
- **Market Data Adapters (`market_data/`):**
  - `Upstox`: Historical candles V3 (`/v3/historical-candle/...`), live/active `/v2/option/chain` only.
  - `Angel One`: SmartAPI `getCandleData` (`1m`–`1d`, excludes `1wk`/`1mo`), **raises `ProviderUnavailableError` for REST option chains**.
  - `market_data.historical.bhavcopy`: Parses Legacy & UDiFF NSE F&O Bhavcopy CSVs (`bid=None`, `ask=None`, `observed_implied_volatility=None`, `SILVER` grade, `EXCHANGE_SETTLEMENT` origin).
  - `market_data.historical`: `SQLiteHistoricalStore`, `JsonlHistoricalStore`, `MockHistoricalDataProvider`, `verify_dataset_snapshot`.
- **Validation & Risk Testing (`backtesting/validation/`, `backtesting/risk_validation/`, `backtesting/analytics/`):** Full Phase 10.8 purged/embargoed walk-forward + `HoldoutRegistry` + multiple-testing suite and Phase 10.9 Basel/Kupiec/Christoffersen/Acerbi-Szekely VaR/ES evaluators.

---

## 3. Research Objectives & Target Registry Summary

All targets enforce five UTC timestamps (`t_obs <= t_issue <= t_start < t_end <= t_label`) and map `[t_issue, t_label]` into `InformationInterval` for overlap purging (details in [ML_DATA_AND_FEATURE_REQUIREMENTS.md](../ML_DATA_AND_FEATURE_REQUIREMENTS.md)):

1. **T1 (`FWD_LOG_RETURN`):** Multi-horizon log-returns $1\text{d}, 5\text{d}, 20\text{d}$ (and conditional quantiles $\tau \in \{0.05, 0.10, 0.50, 0.90, 0.95\}$) evaluated against zero-mean martingale $R^2_{\text{OOS}, 0}$ and pinball loss; corporate-action-adjusted prices required for single equities.
2. **T2 (`DIR_UP_DOWN`, `TAIL_MOVE`):** Friction-thresholded direction and left-tail / extreme-move exceedance indicators evaluated via Log-Loss, Brier Score, PR-AUC, ROC-AUC, and ECE (raw accuracy banned).
3. **T3 (`FWD_REALIZED_VOL`):** Log of frequency-annualized uncentered realized variance $RV^{(H)}_t = \frac{A}{H}\sum_{k=1}^H r_k^2$ (companioned by `core.volatility` HV comparability for $H \ge 20$), evaluated via strictly proper QLIKE and Mincer-Zarnowitz tests.
4. **T4 (`FWD_ATM_IV_CHANGE`, `FWD_SKEW_CHANGE`):** Constant-maturity or fixed-contract $(K, T_{\text{exp}})$ changes gated strictly on historical option chain availability; front/next expiry roll jumps banned.
5. **T5 (`VRP_HARVEST`, `FWD_STRAT_PNL`, `FWD_DRAWDOWN_ALERT`):** Causal $IV^2_t - RV_t^{(H)}$, Phase 10.5 friction-adjusted rules-based structure outcomes, and Phase 10.9 VaR exceedance alerts.

---

## 4. Point-in-Time Feature Architecture & Anti-Leakage Controls

Eleven feature families (`F1` underlying returns, `F2` RV/Parkinson/Garman-Klass/Yang-Zhang/VoV, `F3` IV surface, `F4` trailing VRP, `F5` Bhavcopy OI/Vol ratios, `F6` liquidity/Amihud, `F7` aggregate dealer Greeks, `F8` NSE calendar DTE/holiday gaps, `F9` macro/cross-asset, `F10` causal filtered regime state & entropy, `F11` intraday TOD volume/variance ratios) obey strict separation:
- **Stateless causal computations (`ml/features/`):** Consume ONLY `[t_obs - W_warmup, t_obs]` from `CausalDataView` or `core.volatility`; missing warmups abstain cleanly without zero-padding.
- **Stateful parameters (`ml/training/`):** Winsorizers, scalers, covariances, and calibrators fit exclusively inside training folds (`PreprocessingFitRecord`).
- **Banned Anti-Patterns:** Global normalization, forward-backward HMM smoothing, using Day $T$ post-close EOD Bhavcopy to enter at Day $T$ Close, unpurged overlapping intervals, global feature screening, and survivorship-biased universes.

---

## 5. Market-Regime Detection Design Summary

Defined in [MARKET_REGIME_RESEARCH_DESIGN.md](../MARKET_REGIME_RESEARCH_DESIGN.md):
- **Core State Inputs ($3\text{–}5$ stationary causal variables):** Normalized $\ln\sigma_{\text{EWMA}}$, volatility-shock ratio $\ln(\sigma_{5\text{d}}/\sigma_{60\text{d}})$, vol-normalized 20d trend, trailing drawdown stress, plus conditional trailing VRP when chain data exists.
- **Progression:**
  1. `R1` Deterministic rule-based baseline with symmetric hysteresis bands (requires both threshold clearing AND 2-bar confirmation to exit stress).
  2. `R2` Regularized diagonal/full-covariance GMM ($\Sigma_k + \epsilon I$, $\epsilon \ge 10^{-4}$) as non-sequential emission ablation.
  3. `R3` Strictly forward-filtered HMM computing $\alpha_{t \mid t}(j) = P(S_t = j \mid y_{1:t}; \theta_{\text{train}})$ in log-sum-exp space, initialized via $\pi_{\text{stat}} A = \pi_{\text{stat}}$ with causal pre-fold warm-stepping and canonical ascending volatility centroid sorting (`State 0` = Calm ... `State K-1` = Stress) to prevent fold label switching.
- **Outputs:** Full posterior simplex (`Decimal` normalized to `1.00000000`), normalized Shannon entropy $H^{\text{norm}}_t$, uncertainty flag (`max(p) < 0.65`), dwell duration, and regime-stratified risk/forecast attribution.

---

## 6. Model Hierarchy & Baseline-First Strategy

Models advance strictly in complexity tiers:
- **Stage M0 (Non-ML Benchmarks):** Martingale $0$ / trailing persistence, `EWMA(0.94)` variance, `R1` rule regime, historical unconditional exceedance base rate.
- **Stage M1 (Linear & Generalized Linear Baselines):** Ridge regression (returns, log-RV, IV change), L2-regularized Logistic Regression (direction/tail probability), Quantile Linear / Huber Regression.
- **Stage M2 (Regularized Tree Ensembles):** Depth-constrained `HistGradientBoosting` (max depth 3–5, `min_samples_leaf >= 50`, monotonic/regularized constraints where justified), calibrated strictly via inner-fold validation out-of-fold predictions (Platt sigmoid preferred for $N < 2,000$; isotonic only when $N \ge 2,000$ and positive events $\ge 100$).
- **Deferred Challengers (`M3+`):** `lightgbm`/`xgboost` deferred until tabular volume justifies (>50k independent causal rows); `torch` sequence/deep models explicitly deferred until multi-million-row high-frequency archives exist and simpler learners saturate.

---

## 7. Validation, Purging, Holdout & Risk-Validation Integration

Specified in [ML_VALIDATION_METHODOLOGY.md](../ML_VALIDATION_METHODOLOGY.md):
- Wraps `backtesting.validation` directly (`generate_walk_forward_folds`, `apply_purging_and_embargo`, `run_controlled_parameter_selection`, `run_nested_walk_forward_selection`, `HoldoutRegistry`, `detect_validation_leakage`, `audit_causal_view_boundary`, `compute_deflated_sharpe_ratio`, `compute_benjamini_hochberg_fdr`, `compute_block_bootstrap_ci`).
- Integrates `backtesting.risk_validation` (`evaluate_var_backtest`, `evaluate_es_calibration`, `compare_risk_models`) for tail-quantile and volatility forecasts.
- Enforces six mandatory promotion gates (`G1` Causal Audit -> `G2` Baseline Dominance across $\ge 70\%$ folds -> `G3` Calibration/Risk Tests -> `G4` BH-FDR & DSR multiple-testing adjustment -> `G5` Single Locked Holdout Evaluation -> `G6` $\ge 20$-session Shadow Replay + Human Sign-off).

---

## 8. Data Feasibility Verdict & Phased Target Unlock

- **Immediately Feasible (once historical CSV/broker archives are loaded into `HistoricalRepository`):** Index/equity underlying OHLCV models (`T1` indices, `T2`, `T3`), `F1`/`F2`/`F8`/`F10` features, `R1`/`R2`/`R3` price-volatility regimes.
- **Conditionally Feasible (requires EOD NSE Bhavcopy archive + explicit $r/q$ inputs):** Reconstructed Bhavcopy EOD IV via `core.volatility` tagged `SYNTHETIC_THEORETICAL`, `F3`/`F4`/`F5`/`F7`, fixed-contract EOD `T4`/`T5` tested under Phase 10.5 2x friction stress sweeps.
- **Blocked / Deferred Pending External Paid or New Ingestion Feeds:** Historical L1 option bid-ask spreads (`F6` L1), order-book imbalance, multi-year expired intraday option bars, automated split/dividend adjustments for single equities, and macro/cross-asset regimes (`F9`).

---

## 9. Dependency Strategy & Architecture Decisions

- **Runtime Core Preserved:** Zero additions to `dependencies` in `pyproject.toml`.
- **Optional `ml` Extra:** Stage 11.2 introduces `numpy`, followed by `scipy` and `scikit-learn` in Stage 11.3 inside `[project.optional-dependencies] ml`. `pandas` is excluded from production `ml/` pipelines to prevent silent NaN/index/timezone alignment bugs; `lightgbm`/`xgboost`/`torch` remain deferred.
- **Determinism & Serialization:** `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, fixed `Generator(PCG64(seed))`, bounded `Decimal` boundary formatting (`1e-8`), configurable git-ignored `ml_artifact_root` (e.g., `var/ml_artifacts/`), SHA-256 verified manifests.

---

## 10. Operational Safety, Fail-Closed Runtime Controls & Lifecycle Governance

- State transitions: `RESEARCH -> CANDIDATE -> VALIDATED -> PRODUCTION -> RETIRED`.
- Runtime `ml/inference/` refuses invalid/missing/NaN/non-UTC inputs (`BLOCKED_SCHEMA`), stale feeds (`BLOCKED_STALE_INPUT`), insufficient warmup (`BLOCKED_WARMUP`), severe OOD inputs (`BLOCKED_SEVERE_OOD` when robust $|z| > 8$ or $D_M^2 > \chi^2_{p, 0.9999}$), or active kill switch (`AppSettings.ml_kill_switch_active`), defaulting `ml_inference_enabled=False`.

---

## 11. Independent Design Audit 1 — Findings & Remediations

An adversarial pre-closure review of the four draft design documents uncovered **5 concrete defects (1 High, 3 Medium, 1 Low)**, all remediated directly across the specification files:

| ID | Severity | Location | Finding | Remediation Applied |
| :--- | :--- | :--- | :--- | :--- |
| **A1-H1** | **High** | `ML_DATA_AND_FEATURE_REQUIREMENTS.md` §1 | Unedited drafting note (`WAIT: note how purging actually works...`) and overly wide `InformationInterval` spanning feature lookback $[t_{\text{obs}} - W_{\text{max\_feature}}, t_{\text{label}}]$, which would over-purge expanding history by ~1 year per fold. | Removed drafting note; locked `InformationInterval` strictly to `[t_issue, t_label]` for `apply_purging_and_embargo()`, keeping `[t_obs - W_warmup, t_obs]` governed by `CausalDataView`. |
| **A1-M1** | **Medium** | `ML_DATA_AND_FEATURE_REQUIREMENTS.md` §2 (T3) | `FWD_REALIZED_VOL` omitted split-adjusted prices (`S^{adj}`), hardcoded annualization `252`, and left uncentered second moment vs. `core.volatility` demeaned variance ($H=1$ division by $0$) ambiguous. | Standardized uncentered $\frac{A}{H}\sum r_k^2$ with split-adjusted prices and frequency factor $A$; documented companion comparison against `core.volatility` for $H \ge 20$. |
| **A1-M2** | **Medium** | `ML_FORECASTING_ARCHITECTURE.md` §4 & §6 | Unbounded `Decimal(str(round(...)))` rule lacked explicit scale/simplex normalization rules, lacked BLAS thread pinning, and hardcoded `artifacts/ml/` outside `.gitignore`. | Defined exact `1e-8` quantization + simplex normalization, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, and configurable git-ignored `AppSettings.ml_artifact_root` (`var/ml_artifacts/`). |
| **A1-M3** | **Medium** | `ML_VALIDATION_METHODOLOGY.md` §1 & §3.1 | `OOS R^2` referenced noisy $\bar{y}_{\text{train}}$ for all targets instead of zero-mean martingale benchmark $R^2_{\text{OOS}, 0}$ for returns (`T1`), and omitted `PreprocessingFitRecord` / `SelectionTrialRecord` wiring. | Defined Campbell-Thompson $R^2_{\text{OOS}, 0}$ for returns, persistence $R^2$ for IV changes, and explicitly wired `PreprocessingFitRecord`, `SelectionTrialRecord`, and `ParameterCandidateSpec`. |
| **A1-L1** | **Low** | `MARKET_REGIME_RESEARCH_DESIGN.md` §3 | R1 exit rule wrote *"below $q_{0.72}$ **or** after 2 consecutive bars"*, causing premature exit from crash regimes after 2 days; R3 lacked fold-boundary filter prior $\alpha_{0 \mid -1}$. | Changed to logical conjunction (*below threshold AND shock ratio $\le 1.35$ **for** 2 consecutive sessions*) and specified stationary prior $\pi_{\text{stat}}$ + causal pre-fold warm-stepping. |

---

## 12. Independent Design Audit 2 — Closure Verification

Independent Audit 2 verified all five final Phase 11.1 documents directly in the working tree:
- **Cross-Document Alignment:** Verified target identifiers (`T1`–`T5`), feature identifiers (`F1`–`F11`), regime stages (`R1`–`R3`), promotion gates (`G1`–`G6`), `Decimal`/`float64` boundary quantization rules, and `ml/` vs. `core/`/`backtesting/` isolation match consistently across all five documents.
- **Zero Code & Hygiene Compliance:** Verified zero `.py`, `.toml`, or dependency edits were made; verified clean `git diff --check` output and confirmed `HEAD == 21661fd379463a877882bd85f9401588f09e8931`.
- **Verdict:** Zero remaining Critical, High, Medium, or blocking Low findings. **Phase 11.1 Design Accepted.**

---

## 13. Open Risks & Questions Requiring Data Verification Before Implementation

1. **Historical Data Horizon Depth:** Actual length and continuity of the user's offline NSE Bhavcopy / underlying OHLCV archive determine whether rolling vs. expanding splits and $K=3$ vs. $K=2$ regimes have adequate stress-episode sample count (2016–2025 vs. 2-year sample).
2. **Corporate Action & Dividend Series Source:** Single-stock equity options forecasting remains gated until a clean split/bonus/dividend source is selected or universe stays restricted to NSE index derivatives (`NIFTY`, `BANKNIFTY`, `FINNIFTY`).
3. **Intraday Bar Lookback Policy:** Exact Upstox/SmartAPI lookback caps on `1m`/`5m` history dictate whether Stage 11.2 starts strictly with EOD models before adding intraday microstructure snapshots.

---

## 14. Recommended Staged Roadmap (Phase 11.2+)

| Stage | Scope & Deliverable | Primary Dependency | Exit Verification Gate |
| :--- | :--- | :--- | :--- |
| **Phase 11.2** | `ml/contracts/`, `ml/targets/`, `ml/features/` (causal OHLCV + calendar + volatility features, zero leakage adapter to `CausalDataView`), optional `numpy` dependency, `.gitignore` + `AppSettings.ml_artifact_root` | None (reuses `backtesting.events`, `core.volatility`) | AST boundary tests, synthetic lookahead canary tests, unit coverage $\ge 90\%$ |
| **Phase 11.3** | `ml/regimes/` (`R1` rule baseline, `R2` GMM, `R3` `CausalFilteredHMM`), `ml/validation/` wrapper over `backtesting.validation` & `risk_validation`, Stage `M0`/`M1` models (`EWMA`, `Ridge`, `Logistic`) + `scipy`/`scikit-learn` | Phase 11.2 | Forward-vs-smoothed equivalence leakage traps, label-permutation canonical tests, baseline CV benchmarks |
| **Phase 11.4** | `ml/training/` in-fold calibrators + `ml/models/` `M2` (`HistGradientBoosting`), `ml/registry/` artifact hashing & promotion ledger | Phase 11.3 | Must statistically beat `M0`/`M1` under BH-FDR + DSR before candidate promotion |
| **Phase 11.5** | `ml/inference/` fail-closed live/batch runner, OOD/staleness kill-switch, conditional Bhavcopy EOD IV feature pack (`F3`/`F4`/`F7`) | Phase 11.4 + historical data archive | 20-session shadow replay + operator sign-off |

---

## 15. Explicit Acceptance Decision

**Phase 11.1 — ML Forecasting & Market-Regime Intelligence Architecture** is **APPROVED AND CLOSED FOR IMPLEMENTATION READINESS**. Stage 11.2 may proceed only when explicitly authorized.

# OptionsLab Phase 11.5 Design Report — Advanced ML & Benchmark-Relative Validation

- **Starting Baseline Commit:** `3c1e5c82cdc3a70e3d5ef855a0f7dfbfade4308b` (`feat(ml): implement baseline forecasting models`)
- **Scope:** Phase 11.5 advanced tree-based ensembles (`RANDOM_FOREST_*`, `EXTRA_TREES_*`, `GRADIENT_BOOSTED_*`), RBF Kernel Ridge Regression (`KERNEL_RIDGE_REGRESSION`), fold-isolated hyperparameter selection, permutation/impurity feature importance, and fair same-sample comparison against Phase 11.4 baselines.
- **Preservation & Dependency Boundary:** Zero modifications to Phases 1–10 (`core/`, `market_data/`, `backtesting/`, `config/`, `app/`) and zero rewrites of Phase 11.2–11.4 baseline behavior. Pure deterministic `numpy>=1.26.0` `float64` + `PCG64` implementation without introducing external `scikit-learn`, `scipy`, `pandas`, `lightgbm`, `xgboost`, or `torch` dependencies or OpenMP thread oversubscription.

---

## 1. Model Selection Rationale (Selected vs. Rejected Families)

Available causal EOD datasets over NSE underlying bars have $N \approx 150\text{–}2,500$ observations and $D \approx 5\text{–}20$ correlated numerical predictors. Selected estimators maximize methodological diversity while maintaining determinism, small-sample regularization, and zero-binary serialization integrity:

### Selected Families
1. **Random Forest (`RANDOM_FOREST_REGRESSOR`, `RANDOM_FOREST_CLASSIFIER`) — `tree_models.py`:**
   - Bootstrap-aggregated CART trees (`PCG64(seed)`) with feature subsampling (`max_features_ratio`), depth/leaf limits (`max_depth`, `min_samples_leaf`, `min_samples_split`), and empirical leaf class probabilities for `BINARY_CLASS` (documented uncalibrated until Phase 11.6). Variance-reduction strength under correlated OHLCV indicators.
2. **Extremely Randomized Trees (`EXTRA_TREES_REGRESSOR`, `EXTRA_TREES_CLASSIFIER`) — `tree_models.py`:**
   - Draws randomized cut points uniformly inside each candidate feature's `[min, max]` interval, further reducing split-threshold variance on noisy financial return/volatility ratios.
3. **Gradient Boosted Decision Trees (`GRADIENT_BOOSTED_REGRESSOR`, `GRADIENT_BOOSTED_CLASSIFIER`) — `tree_models.py`:**
   - Additive shallow boosted CART trees ($d_{\max} \in \{2, 3\}$) minimizing MSE (continuous/volatility targets) or binomial log-loss pseudo-residuals ($r_i = y_i - p_i$, Hessian $p_i(1-p_i)$ via exact single Newton-Raphson leaf update $\gamma_J = \sum_{i\in J} r_i / (\sum_{i\in J} h_i + \lambda)$). Supports shrinkage `learning_rate`, row `subsample_ratio`, `l2_leaf_reg`, and optional causal chronological internal-tail early stopping (purged inside `D_train`).
4. **Exact RBF Kernel Ridge Regression (`KERNEL_RIDGE_REGRESSION`) — `kernel_models.py`:**
   - Closed-form dual regression solving $(W^{1/2} K W^{1/2} + \alpha I) \tilde{\beta} = W^{1/2} (y - \bar{y})$ for $K_{ij} = \exp(-\gamma \|z_i - z_j\|^2)$ on training-partition `ROBUST_MEDIAN_IQR` features (`kernel_gamma` explicit or training-only pairwise median heuristic). Enforces `MAX_EXACT_KRR_SAMPLES = 2_500` resource bound.

### Explicitly Rejected / Deferred Families
- **Deep Learning (`LSTM`, `Transformer`, MLPs) / `PyTorch`:** Rejected due to small daily sample sizes ($N \ll 10^4$), high overfitting variance, non-deterministic GPU/thread reductions, and heavy dependency footprint.
- **`scikit-learn` / `lightgbm` / `xgboost`:** Rejected to avoid OpenMP nondeterminism, fragile pickle artifact serialization, and to preserve the existing pure-NumPy AST boundary enforced across `ml/`.
- **Support Vector Machines (`SVR`/`SVC`):** Omitted in favor of `KERNEL_RIDGE_REGRESSION`, which shares smooth RBF expressivity with deterministic SPD closed-form solution and condition-number diagnostics rather than iterative SMO convergence tolerance sensitivity.

---

## 2. Module Design & Contracts

- [enums.py](file:///C:/Users/Hp/OptionsLab/ml/forecasting/enums.py): Extended `ForecastModelFamily`, `HyperparameterMetric`, `FeatureImportanceMethod`.
- [advanced_models.py](file:///C:/Users/Hp/OptionsLab/ml/forecasting/advanced_models.py): Frozen Pydantic contracts (`DecisionTreeNodeRecord`, `DecisionTreeRecord`, `TreeEnsemblePayload`, `KernelRidgePayload`, `FeatureImportanceEntry`, `FeatureImportanceReport`, `ModelTimingSummary`).
- [models.py](file:///C:/Users/Hp/OptionsLab/ml/forecasting/models.py): Backward-compatible bounded hyperparameters on `ForecastModelConfig` and typed immutable payloads (`tree_payload`, `kernel_payload`, `regime_tree_payloads`, `regime_kernel_payloads`) on `FittedForecastArtifact`.
- [hyperparameters.py](file:///C:/Users/Hp/OptionsLab/ml/forecasting/hyperparameters.py) & [model_selection.py](file:///C:/Users/Hp/OptionsLab/ml/forecasting/model_selection.py): Reuses Phase 10.8 `generate_walk_forward_folds` and `run_controlled_parameter_selection(..., allowed_eval_role=FoldPartitionRole.VALIDATION)` strictly inside each outer fold's `D_train` (`MAX_HYPERPARAMETER_CANDIDATES = 24`, complexity tie-breaking, explicit deferral on small samples).
- [feature_importance.py](file:///C:/Users/Hp/OptionsLab/ml/forecasting/feature_importance.py): Strictly separates `TRAINING_IMPURITY` from held-out fold-local `PERMUTATION_VALIDATION` importance, forbids `TRAIN`/`LOCKED_HOLDOUT` inspection, enforces complete `VALID` feature values, and includes explicit non-causality / correlated-feature disclosures.
- [advanced_pipeline.py](file:///C:/Users/Hp/OptionsLab/ml/forecasting/advanced_pipeline.py): Orchestrates nested tuning + same-sample outer purged walk-forward comparison (`AdvancedComparisonReport`), wall-clock `ModelTimingSummary` (`fit_seconds`, `predict_seconds`), and conservative fold-consistency dominance assessment (`>= 60%` fold wins + pooled improvement, never masking weak folds).

---

## 3. Target Compatibility, Limitations & Computational Profile

- **Targets (`DEFAULT_TARGET_CATALOG`):** Continuous `FWD_LOG_RETURN` (`T1`) and `FWD_REALIZED_VOL` (`T3`, clamped against `variance_floor` at emission) support RF/ExtraTrees/GBDT Regressors + KRR. `DIR_UP_DOWN` (`T2`, `BINARY_CLASS`) supports RF/ExtraTrees/GBDT Classifiers only; classification probabilities remain explicitly uncalibrated (pending Phase 11.6).
- **Computational Profile:** Exact CART split search scales $O(B \cdot m_{\text{try}} \cdot D_{\max} \cdot N \log N)$ per ensemble fit; exact RBF KRR solves $O(N^3)$ bounded safely at $N \le 2,500$. Measured integration suite latency across all Phase 11.4 + 11.5 models fits well within seconds per fold.
- **Empirical Disclaimer:** Synthetic tests verify deterministic correctness, nonlinear function approximation (`cos`/`XOR`), dual KRR exactness, temporal isolation, and fair evaluation mechanics; they do NOT establish real-market profitability on live NSE series.

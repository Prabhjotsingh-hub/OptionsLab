# OptionsLab Phase 11.3 Design Report — Causal Market-Regime Detection

- **Baseline Commit:** `e730c4a763f7e48b3a8ef8b89ab8197832681d78`
- **Scope:** `ml/regimes/` subsystem implementing R1 rule-based hysteresis baseline, R2 regularized GMM, R3 strictly log-space forward-filtered HMM, training-only preprocessing, canonical state sorting, usability diagnostics, and Phase 10.8 purged walk-forward evaluation.
- **Preservation & Dependency Boundary:** Zero changes to Phases 1–10 (`core/`, `market_data/`, `backtesting/`). Pure `numpy>=1.26.0,<3.0.0` `float64` linear algebra without introducing `scipy`, `scikit-learn`, or `pandas`.

---

## 1. Package Architecture & Separation of Concerns

```text
ml/regimes/
├── __init__.py       # Sorted public exports (re-exported cleanly in ml/__init__.py)
├── enums.py          # RegimeModelFamily, CanonicalRegimeLabel, PreprocessingMethod, Statuses
├── exceptions.py     # RegimeError, RegimeValidationError, RegimeCausalityError, RegimeFitError, ...
├── provenance.py     # Deterministic SHA-256 dataset & artifact lineage digests
├── models.py         # Frozen Pydantic v2 contracts, simplex & transition-matrix validation
├── features.py       # 5-feature OHLCV regime subset + training-only preprocessing fit/transform
├── diagnostics.py    # Shared Cholesky Gaussian log-PDF, logsumexp, canonical sort, stability metrics
├── rules.py          # R1 RuleBasedHysteresisClassifier + immutable RuleHysteresisState carryover
├── gmm.py            # R2 Regularized EM Gaussian Mixture Model + fold-isolated K selection
├── hmm.py            # R3 Baum-Welch training (train split) + causal log-space forward filter
└── pipeline.py       # CausalDataView -> CausalFeaturePipeline -> R1/R2/R3 walk-forward comparison
```

Key architectural invariants:
- **Zero Hidden Mutable State:** `RuleBasedHysteresisClassifier.infer_step` and `infer_hmm_step` pass immutable state dataclasses (`RuleHysteresisState`, `HMMFilterState`) explicitly so repeated inference on prefixes is bit-for-bit invariant.
- **Strict Fit/Inference Boundary:** Preprocessing (`FittedPreprocessingArtifact`) and Gaussian/HMM parameters fit exclusively on `[training_start_utc, training_end_utc]` with causal availability checks (`available_at_utc <= training_end_utc`). Out-of-sample inference (`enforce_causal_training_boundary=True`) rejects timestamps $\le \text{training\_end\_utc}$.

---

## 2. Regime Feature Set & Preprocessing Contract

Selected 5 non-redundant Phase 11.2 catalog features (`DEFAULT_REGIME_FEATURE_IDS`, all v1.0.0):
1. `vol_realized_ann_20p` (ANNUALIZED_VOLATILITY, lookback/warmup 21): Primary volatility level.
2. `vol_ratio_5p_20p` (VOLATILITY_RATIO, lookback/warmup 21): Short-vs-medium volatility shock ratio.
3. `trend_ewma_ratio_12_26` (PRICE_RATIO, lookback 26 / warmup 78): Exponential drift direction vs chop.
4. `trend_efficiency_20p` (EFFICIENCY_RATIO, lookback/warmup 21): Path efficiency in $[0, 1]$.
5. `range_atr_rel_14p` (RANGE_RATIO, lookback/warmup 15): Gap-inclusive relative true range amplitude.

Zero option bid-ask, order-book, or observed IV fields are fabricated. `fit_preprocessing_artifact` estimates center/scale (`STANDARD_ZSCORE` or `ROBUST_MEDIAN_IQR`) strictly inside training windows and rejects constant/degenerate features (`scale < min_scale_floor`).

---

## 3. R1, R2, and R3 Formulations & Causal Semantics

- **R1 (`rules.py`):** 3-tier configurable volatility baseline (`LOW_VOLATILITY`, `NORMAL_VOLATILITY`, `HIGH_VOLATILITY_STRESS`) with symmetric entry/exit hysteresis bands and multi-bar confirmation (`enter_confirm_bars`, `exit_confirm_bars`). Stress escalations take strict precedence over calm rules; missing/warmup vectors abstain without advancing hysteresis counters. Initial thresholds (`0.12`/`0.145`/`0.19`/`0.22`, ratio `1.25`/`1.45`) are explicitly labeled uncalibrated research defaults.
- **R2 (`gmm.py`):** Pure NumPy seeded EM (`PCG64`, `KMEANS_PLUS_PLUS` or `VOLATILITY_QUANTILES`) with `FULL_RIDGE` or `DIAGONAL_SHRINKAGE` ($\Sigma_k + \epsilon I$), Cholesky exact log-PDF evaluation, eigenvalue/condition tracking, component collapse detection (`nk < max(2, min_ratio * N)`), canonical permutation sorted by ascending back-transformed `vol_realized_ann_20p` centroid, and fold-isolated `select_gmm_model_order_within_fold`.
- **R3 (`hmm.py`):** Private scaled log-space Baum-Welch training strictly inside $\mathcal{D}_{\text{train}}$, lazy-chain power iteration for stationary $\pi_{\text{stat}}$, canonical state permutation (`A_canon`, `pi0_canon`, `emissions`), and strictly decoupled log-sum-exp causal forward filter computing $P(S_t \mid y_{1:t})$ without ever invoking backward-pass smoothing during causal inference.

---

## 4. Verification, Audits & Limitations

- **Verification:** All `33` ML tests (Phase 11.2 + Phase 11.3 unit & integration tests, hand-calculated scalar HMM forward oracle, and prefix-vs-prefix+future-suffix invariance check) passed alongside `mypy --strict ml`, Ruff linting, and Ruff formatting.
- **Limitations:** Detected regimes are latent statistical classifications (descriptive only, not guaranteed trading signals); synthetic storage integration verifies causal correctness and determinism, not empirical NSE profitability. Multi-year external OHLCV/Bhavcopy ingestion remains required for empirical backtesting.

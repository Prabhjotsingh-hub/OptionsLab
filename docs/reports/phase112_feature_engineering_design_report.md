# OptionsLab Phase 11.2 Design Report — Point-in-Time Historical Feature Engineering

- **Baseline Commit:** `3b3b83a63d25fb0afbe4fbaab0c33fe42a8bbd06`
- **Scope:** `ml/` top-level package, `ml/features/` causal historical feature engineering pipeline, domain contracts, provenance lineage, numerical float64/Decimal boundaries, and unit/adversarial tests.
- **Preservation Boundary:** Zero modifications to `core/`, `market_data/`, `backtesting/`, `config/`, or `app/`.

---

## 1. Delivered Module Architecture

```text
ml/
├── __init__.py                   # Sorted public exports re-exported from ml.features
└── features/
    ├── __init__.py               # Subpackage public API & sorted exports
    ├── enums.py                  # FeatureFamily, FeatureUnit, Policies, PriceSeriesBasis, Statuses
    ├── exceptions.py             # MLError, MLValidationError, CausalFeatureLeakageError, etc.
    ├── models.py                 # Immutable contracts, validator checks, isolated Decimal conversion
    ├── provenance.py             # Deterministic SHA-256 input & pipeline lineage hashes
    ├── catalog.py                # DEFAULT_FEATURE_CATALOG (23 canonical OHLCV features v1.0.0)
    ├── returns.py                # Simple, log, lagged, and cumulative return float64 kernels
    ├── volatility.py             # Sample log-return std, uncentered annualized RV, vol ratios
    ├── momentum.py               # ROC, price-to-SMA, and lagged cumulative return kernels
    ├── trend.py                  # SMA ratio, fixed-window causal EWMA ratio, Kaufman efficiency ratio
    ├── volume.py                 # Volume change, relative SMA, rolling z-score, HL range, relative ATR
    └── pipeline.py               # CausalFeaturePipeline consuming Phase 10 CausalDataView
```

---

## 2. Implemented Feature Families & Formulas (`DEFAULT_FEATURE_CATALOG` v1.0.0)

| Family | Feature IDs | Mathematical Formula (Causal Window $\le t_{\text{obs}}$) | Lookback / Warmup | Unit |
| :--- | :--- | :--- | :--- | :--- |
| **Returns** | `ret_simple_1p`, `ret_log_1p`, `ret_log_lag1p`, `ret_cum_simple_5p`, `ret_cum_log_5p`, `ret_cum_log_20p` | $P_t/P_{t-1}-1$, $\ln(P_t/P_{t-1})$, $\ln(P_{t-1}/P_{t-2})$, $P_t/P_{t-N}-1$, $\ln(P_t/P_{t-N})$ | `2` / `3` / `6` / `21` | `SIMPLE_RETURN` / `LOG_RETURN` |
| **Realized Volatility** | `vol_std_logret_5p`, `vol_std_logret_20p`, `vol_realized_ann_5p`, `vol_realized_ann_20p`, `vol_realized_ann_60p`, `vol_ratio_5p_20p` | Sample std (`ddof=1`); uncentered $\sqrt{\frac{A}{W}\sum r_i^2}$ ($A=252$ default); $\text{RV}_5/\text{RV}_{20}$ | `6` / `21` / `61` | `PERIODIC_VOLATILITY` / `ANNUALIZED_VOLATILITY` / `VOLATILITY_RATIO` |
| **Momentum** | `mom_roc_10p`, `mom_price_to_sma_20p`, `mom_lag_cum_ret_5p_lag1` | $P_t/P_{t-10}-1$, $P_t/\text{SMA}_{20}(P_t)-1$, $P_{t-1}/P_{t-6}-1$ | `11` / `20` / `7` | `SIMPLE_RETURN` / `PRICE_RATIO` |
| **Trend** | `trend_sma_ratio_10_20`, `trend_ewma_ratio_12_26`, `trend_efficiency_20p` | $\text{SMA}_{10}/\text{SMA}_{20}-1$; causal fixed-window $\text{EWMA}_{12}/\text{EWMA}_{26}-1$ ($\alpha=2/(S+1)$, 78-bar window); $|P_t-P_{t-20}|/\sum|P_i-P_{i-1}|$ | `20` / `78` / `21` | `PRICE_RATIO` / `EFFICIENCY_RATIO` |
| **Volume & Range** | `vol_change_1p`, `vol_rel_sma_20p`, `vol_rolling_zscore_20p`, `range_hl_rel_1p`, `range_atr_rel_14p` | $V_t/V_{t-1}-1$, $V_t/\text{SMA}_{20}(V)$, $(V_t-\bar{V}_{20})/s_{20}$, $(H_t-L_t)/P_t$, $\text{ATR}_{14}/P_t$ | `2` / `20` / `1` / `15` | `VOLUME_CHANGE` / `VOLUME_RATIO` / `Z_SCORE` / `RANGE_RATIO` |

---

## 3. Causal, Calendar, Corporate-Action & Numerical Controls

1. **Repository-Boundary Causality:** `CausalFeaturePipeline` accepts strictly `backtesting.events.CausalDataView`, verifies `prediction_timestamp_utc <= causal_view.current_clock_utc`, re-verifies `bar.available_at_utc <= prediction_timestamp_utc` and `observation_timestamp_utc <= prediction_timestamp_utc`, and never invokes `datetime.now()`.
2. **Calendar Continuity (`HistoricalExchangeCalendar`):** Distinguishes exchange holidays (`CalendarDayOverride`) from unexcused missing expected sessions (`next_trading_day` continuity + intraday bar delta checks + trailing stale session check), emitting `MISSING_SESSION` (or raising `FeatureMissingDataError` under `FAIL_CLOSED`) without zero-padding or forward-filling.
3. **Lifecycle & Corporate Actions:** Enforces single visible `ACTIVE` `HistoricalInstrumentVersion`, rejects mixed `is_adjusted` bars (`FeatureCorporateActionError`), rejects `ADJUSTED_CLOSE` without verified `adjustment_factor` on split/bonus revisions, and blocks unadjusted windows crossing split/capital events (`CORPORATE_ACTION_UNVERIFIED`).
4. **Optional `numpy` Dependency & Context Isolation:** Added `"numpy>=1.26.0,<3.0.0"` under `[project.optional-dependencies] ml` in `pyproject.toml`, keeping core runtime dependencies untouched, running kernels under `np.errstate(all="raise")` with finite/positive guards, and isolating `Decimal` boundary quantization via `localcontext()`.

---

## 4. Known Data & Scope Boundaries

- **Unsupported Features Excluded:** No historical option L1 bid-ask spreads, order-book imbalance, or observed implied volatility features are exposed because `market_data.historical` Bhavcopy records contain `bid=None, ask=None, observed_implied_volatility=None`.
- **Synthetic Testing Caveat:** Integration checks exercise deterministic `SQLiteHistoricalStore -> CausalDataView -> CausalFeaturePipeline -> FeatureVector + FeatureProvenance` behavior on synthetic OHLCV fixtures and do not constitute empirical live-market profitability validation.

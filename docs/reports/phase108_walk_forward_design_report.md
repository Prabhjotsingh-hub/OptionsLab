# OptionsLab — Phase 10.8 Architecture & Design Report
## Purged Walk-Forward Validation, Embargo Controls & Locked Holdout Evaluation

**Phase:** 10.8  
**Baseline Commit:** `ae814521f92b1886d83e924a4e64910f2fae9d7c` (`feat(backtesting): implement performance analytics and friction sweeps`)  
**Subsystem Location:** `backtesting/validation/` (strictly outside protected `core/`)  
**AST & Numerical Policy:** Pure 64-digit `Decimal` in isolated contexts, zero `float` literals, zero `random` imports (deterministic SHA-256 integer PRNG), zero `datetime.now()` calls, and Pydantic v2 frozen models.

---

## 1. Subsystem Boundaries & Integration Map

`backtesting/validation/` builds directly atop:
- **Phases 1–9 (`core/`):** Reuses `core.pricing.standard_normal_cdf` as the certified pure-`Decimal` normal CDF oracle (inverting it via safeguarded Newton-bisection for $\Phi^{-1}(p)$ without duplicating math inside `core/`). `core/` remains completely untouched.
- **Phase 10.4 (`backtesting/events/`):** Integrates with `CausalDataView` and `SimulationClock` to validate query cutoff discipline and detect future-available records relative to fold and holdout boundaries without duplicating `HistoricalQueryFilter` logic.
- **Phase 10.7 (`backtesting/analytics/`):** Consumes `PerformanceAnalyticsReport`, `ReturnSeriesSummary`, `DrawdownSummary`, `TradeStatisticsSummary`, `RiskAdjustedPerformanceSummary`, `BenchmarkComparisonResult`, and `FrictionSweepComparisonResult` to produce fold-level and strictly stitched OOS aggregate validation reports.

---

## 2. Temporal Data Model & Information Intervals

Every sample enters validation as an immutable `TemporalObservation`:
- `sample_id: str` — unique identifier (duplicate `sample_id` rejected globally across a dataset).
- `observation_timestamp_utc: datetime` — raw market timestamp observed (`tz`-aware, normalized to UTC).
- `signal_timestamp_utc: datetime` — time signal was computed (`>= observation_timestamp_utc`).
- `decision_timestamp_utc: datetime` — trading decision cutoff (`>= signal_timestamp_utc`).
- `entry_timestamp_utc: datetime | None` — position entry (`>= decision_timestamp_utc` when present).
- `exit_timestamp_utc: datetime | None` — position close/expiry (`>= entry_timestamp_utc` when present).
- `label_available_at_utc: datetime` — earliest UTC moment when the outcome/label is publicly knowable (`>= decision_timestamp_utc`, and `>= exit_timestamp_utc` when present).
- `information_interval: InformationInterval(start_utc, end_utc)` — full causal footprint (`start_utc <= observation_timestamp_utc`, `end_utc >= label_available_at_utc`, and `end_utc >= exit_timestamp_utc` when present).
  - For options trades and multi-leg strategies with differing holding horizons, `end_utc` explicitly covers the latest leg exit/expiry settlement availability (`enforce_outcome_after_exit=True`). Assuming `end_utc == signal_timestamp_utc` is prohibited for any sample with an outcome horizon.

---

## 3. Deterministic Chronological Fold Construction (`folds.py`)

No random shuffling is ever performed. Observations are sorted strictly ascending by `(observation_timestamp_utc, decision_timestamp_utc, sample_id)`.

### 3.1 Supported Topologies
1. **`ROLLING` (2-way `[Train | Eval]` or 3-way `[Train | Val | Test]`):**
   - Training window starts at $T_0 + k \cdot \Delta_{\text{step}}$ with fixed width $W_{\text{train}}$.
   - Development/inner-validation + test windows follow sequentially after explicit `purge_gap_seconds` / `embargo_duration_seconds`.
2. **`EXPANDING` (2-way or 3-way):**
   - Training window stays anchored at `dataset_start_utc`, expanding end boundary $T_{\text{train}, k} = T_0 + W_{\text{init}} + k \cdot \Delta_{\text{step}}$.
3. **Locked Holdout Exclusion:**
   - When `holdout_start_utc` is configured, no fold may schedule any `TRAIN`, `VALIDATION`, or `TEST` window boundary strictly past `holdout_start_utc` (`fold.outer_end_utc <= holdout_start_utc`), and samples whose `information_interval.end_utc > holdout_start_utc` are quarantined from development.

### 3.2 Fold Retention & Minimum Counts
Every fold verifies `min_train_observations`, `min_validation_observations` (in 3-way mode), and `min_test_observations`. Empty or under-populated folds either raise `FoldConstructionError` (`allow_empty_folds=False`, default) or are recorded explicitly as suppressed/excluded folds (`allow_empty_folds=True`) with full audit counts.

---

## 4. Purging & Embargo Mathematics (`purging.py`)

Purging and embargo are strictly separate mechanisms:

1. **Purging (Backward & Mutual Information-Interval Overlap):**
   - Given protected evaluation sample set $\mathcal{E}_k$ (plus evaluation window bounds $[E_{\text{start}}, E_{\text{end}})$):
   - Configurable interval semantics (`OverlapBoundaryMode`):
     - `INCLUSIVE_ENDPOINTS` (conservative default): $A$ overlaps $B$ iff $A_{\text{start}} \le B_{\text{end}} \land B_{\text{start}} \le A_{\text{end}}$ (purges exact touching boundary `A.end == B.start`).
     - `HALF_OPEN`: $A$ overlaps $B$ iff $A_{\text{start}} < B_{\text{end}} \land B_{\text{start}} < A_{\text{end}}$ (retains adjacent non-overlapping intervals where `A.end == B.start`).
   - Any training sample $i \in \mathcal{T}_k$ is purged (`PURGED_OVERLAPPING_INFO`) if `info(i)` intersects any `info(e)` for $e \in \mathcal{E}_k$ OR intersects the evaluation interval bounds. Additionally, if `label_available_at_utc(i) > train_cutoff_utc`, sample $i$ is excluded as `EXCLUDED_FUTURE_LABEL_AVAILABILITY`.
2. **Embargo (Post-Evaluation Buffer Guard):**
   - Prevents training observations immediately *after* an evaluation window $[E_{\text{start}}, E_{\text{end}})$ from absorbing serially correlated residuals/volatility shocks:
     - `FIXED_DURATION`: excludes any training observation with $E_{\text{end}} \le t_{\text{obs}, i} \le E_{\text{end}} + \Delta_{\text{embargo}}$ (inclusive end boundary tested explicitly).
     - `OBSERVATION_COUNT`: excludes the first $M_{\text{embargo}}$ chronological observations strictly satisfying $t_{\text{obs}, i} \ge E_{\text{end}}$.
     - `NONE`: zero post-evaluation embargo.
   - Percentage-based embargo is *never* substituted silently for time duration; only explicit UTC duration or exact post-eval observation count is permitted.
   - Every retained, purged, embargoed, or out-of-window sample emits an immutable `FoldExclusionRecord`.

---

## 5. Parameter Selection, Nested Validation & Locked Holdout (`selection.py`, `holdout.py`)

### 5.1 Controlled Parameter Selection & Nested Walk-Forward
- Development selection operates strictly on `TRAIN` / `VALIDATION` (inner) partitions. Passing `TEST` or `HOLDOUT` samples raises `SelectionContaminationError`.
- Records complete `ParameterSelectionHistory`: every candidate tested, primary objective metric, deterministic tie-breaking policy (`FIRST_LEXICOGRAPHIC_ID`, `PREFER_LOWER_PARAMETER_COMPLEXITY`, `PREFER_HIGHER_SAMPLE_COUNT`), and `validation_window_eval_counts`. Exceeding `max_evaluations_per_validation_window` triggers `SelectionContaminationError` (or recorded warning/leakage finding in audit mode).
- `run_nested_walk_forward_selection()` splits each outer `TRAIN` block into inner purged chronological train/val sub-folds, picks the single best parameter config per outer fold strictly on inner validation, and scores only that winner on untouched `OUTER_TEST`—explicitly separating inner selection score from true OOS score.

### 5.2 Locked Holdout Governance & Honest Security Disclosure
- `HoldoutRegistry` anchors `holdout_start_utc` strictly after `dev_end_utc`, freezes `frozen_protocol_sha256` (protocol + selected parameters + friction policy) and `holdout_data_sha256`, and enforces single-shot evaluation (`LOCKED -> EVALUATED`).
- Any repeat evaluation attempt (`LOCKED` already transitioned to `EVALUATED`) or post-holdout parameter edit raises `HoldoutContaminationError` and appends a tamper-evident violation event.
- **Explicit Limitation:** `HoldoutRegistry` provides **process-level / persisted-journal governance** in Python, NOT cryptographic hardware/DRM enforcement or OS-level separate repository isolation.

---

## 6. Data Leakage Diagnostics (`leakage.py`)

`detect_validation_leakage()` audits:
1. Future observation/decision timestamps (`obs_ts > clock_utc`, non-chronological fold boundaries).
2. Future availability (`available_at_utc > cutoff_utc`) across `TemporalObservation`, `BenchmarkObservation`, and optional `CausalDataView` queries.
3. Label leakage (`label_available_at_utc > train_cutoff_utc` or `info_end > dev_cutoff_utc`).
4. Retained overlapping training intervals overlapping evaluation intervals.
5. Cross-partition duplicates (`sample_id` appearing across `TRAIN`, `VALIDATION`, `TEST`, or `HOLDOUT`).
6. Preprocessing leakage (`PreprocessingFitRecord`: rejects scalers/encoders/volatility buckets whose `fitted_max_available_utc > allowed_train_cutoff_utc` or `fitted_max_timestamp_utc > allowed_train_end_utc`).
7. Benchmark and normalization leakage across full dataset horizons.
8. Repeated holdout peeking or tuning after holdout evaluation (`HoldoutRegistry` violation records).

---

## 7. Statistical Methodology & Phase 10.7 Integration (`statistics.py`, `reporting.py`)

1. **Deflated Sharpe Ratio (Bailey & López de Prado, 2014):**
   - Expected maximum null Sharpe across $N$ trials with non-annualized cross-trial variance $V_{\text{SR}}$:
     $$\text{SR}_0^* = \sqrt{V_{\text{SR}}} \left[(1 - \gamma)\Phi^{-1}\!\left(1 - \frac{1}{N}\right) + \gamma \Phi^{-1}\!\left(1 - \frac{1}{N e}\right)\right]$$
     ($\gamma \approx 0.5772156649\ldots$; when trial return matrix is provided, $N_{\text{eff}}$ is also estimated and reported alongside raw $N$).
   - Deflated Sharpe Probability using Phase 10.7 sample skewness $\hat{\gamma}_3$, excess kurtosis $e_4$ (raw kurtosis $\hat{\gamma}_4 = e_4 + 3$, so $\frac{\hat{\gamma}_4 - 1}{4} = \frac{e_4 + 2}{4}$):
     $$\text{DSR} = \Phi\!\left(\frac{(\widehat{\text{SR}} - \text{SR}_0^*)\sqrt{T - 1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{\text{SR}} + \frac{e_4 + 2}{4}\widehat{\text{SR}}^2}}\right)$$
   - Suppresses cleanly (`UNDEFINED_*`) when $T < 4$, $N \ge 2$ with $V_{\text{SR}} \le 0$ (`UNDEFINED_ZERO_DENOMINATOR`), or non-positive denominator variance.
2. **Benjamini–Hochberg / Benjamini–Yekutieli FDR:** Step-up monotone adjusted $q$-values preserving input order and reporting rejection count at $q \le \alpha$.
3. **Deterministic Block Bootstrap CI:** Pure-integer SHA-256 counter PRNG supporting `STATIONARY_GEOMETRIC` (Politis–Romano) and `CIRCULAR_FIXED` block resampling over periodic return series; computes confidence bounds on mean periodic return, periodic Sharpe, and wealth max drawdown.
4. **Aggregate Phase 10.7 Reporting:** Preserves every `FoldValidationSummary` individually alongside chained OOS return compounding, pooled trade counts/P&L/fees, worst-fold drawdown, and dispersion quartiles—never averaging fold Sharpe or CAGR.

---

## 8. Resource Limits & Risks

| Bound Constant | Value | Protects Against |
| :--- | :--- | :--- |
| `MAX_VALIDATION_OBSERVATIONS` | `250_000` | Memory exhaustion on sample ingestion |
| `MAX_WALK_FORWARD_FOLDS` | `500` | Runaway fold generation & quadratic purge overhead |
| `MAX_PARAMETER_CANDIDATES` | `1_000` | Grid-search bloat in selection history |
| `MAX_NESTED_OUTER_FOLDS` | `100` | Combinatorial inner/outer nesting explosion |
| `MAX_BOOTSTRAP_RESAMPLES` | `5_000` | CPU stall in pure-Decimal bootstrap loops |
| `MAX_LEAKAGE_FINDINGS` | `10_000` | Unbounded diagnostic list serialization |
| `MAX_SERIALIZED_VALIDATION_REPORT_BYTES` | `10 MiB` | Disk/envelope bloat on report persistence |

**Known Risks & Limitations:** Software causality depends on upstream `available_at_utc` and `information_interval` fidelity; small $N$ or extreme kurtosis can render DSR indeterminate (`UNDEFINED_CONVERGENCE_FAILURE` or `UNDEFINED_ZERO_DENOMINATOR`); historical significance never implies future profitability.

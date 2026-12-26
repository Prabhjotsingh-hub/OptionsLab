# OptionsLab Phase 12 — Ranking and Selection Engine (`strategy/ranking.py`)

**Entry Points:**
- `strategy.ranking.compute_pareto_dominance(vector_a, vector_b, *, tolerance=Decimal("0")) -> bool`
- `strategy.ranking.assign_pareto_frontiers(vectors_by_id, *, tolerance=Decimal("0")) -> tuple[tuple[str, ...], ...]`
- `strategy.ranking.rank_and_select_strategies(context, candidates, evaluations, *, ranking_config=None, portfolio_assessments=None, prior_rejections=()) -> StrategyRankingAndSelectionResult`

**Purpose:** Evaluate candidate strategies, their Stage 12.4 quantitative metrics, and optional Stage 12.5 portfolio risk-overlay assessments into an auditable, deterministic, strictly non-executable ranking and selection output using a candidate-independent 5-objective Pareto vector, explicit calibration provenance gating, and simplex weight-sensitivity checks.

---

## 1. Architecture & Strict Purity Boundaries

1. **Research-Only, Non-Executable Boundary:**
   - Outputs carry `research_only=True`, `live_trading_authorized=False`, `CalibrationAvailabilityStatus`, `is_empirically_calibrated`, and `is_provisional`.
   - `strategy/ranking.py` imports zero numerical/ML libraries (`numpy`, `scipy`, `pandas`, `sklearn`), zero HTTP/network clients, and zero wall-clock calls (`datetime.now`, `time.time`).
   - All financial arithmetic runs inside an isolated `Decimal` context (`prec=50`, `ROUND_HALF_EVEN`, clearing ambient `Inexact`/`Rounded` traps); public boundary inputs coerce through `_ranking_dec`, translating `DomainValidationError` into `StrategyRankingError`.
   - `strategy/__init__.py` keeps `__all__ == ()` until Stage 12.8 root consolidation.

2. **Two-Stage Architecture (Hard Eligibility Gates -> Pareto Frontier + Utility Ranking):**
   - Stage 12.6 never compensates for failed feasibility or risk limits via weighted utility scores. Every candidate passes `_evaluate_candidate_eligibility` before entering the 5-objective vector construction, Pareto frontier peeling, or composite utility scoring.
   - If `candidates` or `evaluations` is passed as `CandidateGenerationResult` or `StrategyEvaluationBatchResult`, prior rejection records (`rejected_candidates`) may also be merged alongside explicit `prior_rejections`.

---

## 2. Hard Eligibility, Compatibility & Live Analytical Gates

Candidates are evaluated in canonical `sorted(candidate_id)` order; each candidate receives a `CandidateEligibilityDecision`, and ineligible candidates emit a `StrategyRejectionRecord` with explicit `RejectionReasonCode`:

1. **Live Operating Mode & Provenance Non-Bypassability (`OperatingMode.LIVE_ANALYTICAL`):**
   - `rank_and_select_strategies` unconditionally forbids `ranking_config.require_non_synthetic_in_live=False` when `context.operating_mode == OperatingMode.LIVE_ANALYTICAL` (raises `StrategyDataProvenanceError`).
   - Rejects contexts with `is_live_eligible == False` (`INCOMPATIBLE_OPERATING_MODE`).
   - Rejects synthetic candidates, synthetic evaluations, and synthetic portfolio assessments (`SYNTHETIC_DATA_BLOCKED`).
   - Rejects evaluation metrics sourced from `THEORETICAL_PROXY_GBM` or `DEGRADED_UNAVAILABLE` (`UNVALIDATED_ML_FORECAST`) because unvalidated / proxy expected returns cannot certify live analytical selection.
   - Also forbids calibration downgrade in `LIVE_ANALYTICAL`: missing or invalid empirical calibration raises `StrategyRankingError` / `StrategyDataProvenanceError` rather than falling back to provisional equal weights.

2. **Input Completeness, Parity & Structural Truth:**
   - Missing evaluation metrics -> `MISSING_REQUIRED_RISK_DATA`.
   - Context/checksum mismatch across candidate, evaluation, or portfolio assessment -> `StrategyContextError`; `cand.family != ev.family` or `cand.strategy.currency != ev.currency` -> `StrategyValidationError` / `StrategyContextError`; `ev.evaluation_horizon_days > cand.evaluation_horizon_days` -> `StrategyRankingError`.
   - Undefined-risk families (`_FAMILY_STRUCTURAL_TRUTH[cand.family]["defined_risk"] == False`) are rejected unless `ranking_config.allow_undefined_risk=True` (`UNDEFINED_RISK_BLOCKED`).
   - Degraded proxy physical distributions (`EvaluationMetricStatus.DEGRADED_PROXY`) are rejected when `allow_degraded_proxy_evaluation=False` (`MISSING_REQUIRED_RISK_DATA`).
   - Evaluation horizon exceeding `max_evaluation_horizon_days` -> `INCOMPATIBLE_OBJECTIVE_DOMAIN`.
   - Evaluation status `FAILED` or missing/non-finite expected ROC, friction-stressed `1.5x` ROC, POP, tail ES (`95%`), model uncertainty band, or round-trip cost -> `MISSING_REQUIRED_RISK_DATA`.

3. **Economic Viability & Minimum POP Gates:**
   - Fails if `expected_return_on_capital < min_expected_roc` (`NEGATIVE_NET_EXPECTED_VALUE`), recording `observed_value` and `threshold_value`.
   - Fails if `require_positive_15x_friction_ev=True` and `expected_roc_at_1_5x_friction <= 0` (`NEGATIVE_NET_EXPECTED_VALUE`).
   - Fails if `min_pop_p is not None` and `probability_of_profit_p < min_pop_p` (`NEGATIVE_NET_EXPECTED_VALUE`), recording POP `observed_value` and `threshold_value`.
   - Fails if `max_loss_amount is not None and max_loss_amount < 0` or invalid capital basis (`INSUFFICIENT_CAPITAL_COVERAGE` / `MISSING_REQUIRED_RISK_DATA`).

4. **Portfolio Compatibility Gates:**
   - When `require_portfolio_assessment=True`, missing assessments or `portfolio_assessed=False` reject with `PORTFOLIO_RISK_BREACH`.
   - Assessment `candidate_id` or `family` mismatch rejects via `StrategyPortfolioError`; `capital_margin_impact.candidate_currency != cand.strategy.currency` or `capital_margin_impact.base_currency != baseline_exposure.base_currency` raises `StrategyPortfolioError`.
   - Blocking portfolio outcomes map explicitly to `LIQUIDITY_CONSTRAINTS_FAILED` (`BLOCKED_CASH_SHORTFALL`), `PORTFOLIO_VAR_ES_BREACH` (`BLOCKED_VAR_ES_LIMIT`), `PORTFOLIO_CONCENTRATION_BREACH` (`BLOCKED_CONCENTRATION_LIMIT`), `PORTFOLIO_GREEK_BREACH` (`BLOCKED_GREEK_LIMIT`), or `PORTFOLIO_RISK_BREACH` (`BLOCKED_STRESS_LOSS`).
   - When `block_when_preexisting_portfolio_breach=True`, unresolved non-reducing pre-existing limit breaches (`WORSENS_EXISTING_BREACH`, `UNCHANGED_EXISTING_BREACH`) reject with `PREEXISTING_PORTFOLIO_BREACH`.
   - When `require_portfolio_es_when_assessed=True`, `portfolio_assessed=True` without a primary tail-risk methodology entry rejects with `MISSING_REQUIRED_RISK_DATA`.

---

## 3. Candidate-Independent 5-Objective Vector & Normalization

Every eligible candidate maps deterministically to a 5-element `ParetoObjectiveVector` whose coordinates are normalized purely from candidate, evaluation, and portfolio properties (**strict Independence of Irrelevant Alternatives (IIA) — no batch min-max normalization**):

| # | Objective Name | Direction | Raw Formula | Clipped Domain (`normalized_value`) | Pareto Coordinate (`pareto_coordinate`) | Unit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `net_roc_norm` | `MAXIMIZE` | `ev.capital_and_risk.expected_return_on_capital` | `[-1, 2]` | `normalized_value` | `dimensionless_ratio` |
| 2 | `tail_es_norm` | `MINIMIZE` | `abs(es_95) / capital_required` (`es_95` positive loss magnitude) | `[0, 5]` | `-normalized_value` | `dimensionless_ratio` |
| 3 | `model_uncertainty_norm` | `MINIMIZE` | `(uncertainty_band or fallback_es_diff) / capital_required` | `[0, 5]` | `-normalized_value` | `dimensionless_ratio` |
| 4 | `liquidity_drag_norm` | `MINIMIZE` | `ev.cost_and_friction.expected_round_trip_cost / capital_required` | `[0, 2]` | `-normalized_value` | `dimensionless_ratio` |
| 5 | `portfolio_es_norm` | `MINIMIZE` | `incremental_es_base / max(cap_base, 0.01 * max(0, portfolio_equity_base))` when assessed with tail impact, else `0` (`NOT_ASSESSED`) | `[-2, 5]` | `-normalized_value` | `dimensionless_ratio` |

**Key Normalization Details:**
- **Uncertainty Fallback:** When `ev.physical_distribution.uncertainty_band_value` is `None`, the engine falls back to `abs(physical_expected_shortfall_95 - risk_neutral_expected_shortfall_95)` (if both are available, setting `model_uncertainty_norm` status accordingly); if neither exists, candidate fails earlier in eligibility (`MISSING_REQUIRED_RISK_DATA`).
- **Multi-Currency FX Scaling (`portfolio_es_norm`):** `cap_base = capital_required * port.capital_margin_impact.fx_rate_to_base`. The denominator is `max(cap_base, Decimal("0.01") * max(Decimal("0"), baseline_exposure.portfolio_equity_base))`. If `portfolio_equity_base <= 0`, the denominator cleanly falls back to `cap_base > 0`.
- **Cross-Candidate Objective Domain Comparability:** All eligible candidates in a single ranking call must share identical `comparable_domain_key` (`context_id`, currency/base-currency scope, portfolio-assessed flag, portfolio-ES presence, and `primary_tail_risk_methodology`) and (when `require_uniform_evaluation_horizon=True`, the default) identical `evaluation_horizon_days`. Mixed domains or horizons fail fast with `StrategyRankingError`.

---

## 4. Pareto Dominance, Frontier Assignment & Tolerance Guards

- **Pareto Maximization Coordinates:** `z(c) = (net_roc_norm, -tail_es_norm, -model_uncertainty_norm, -liquidity_drag_norm, -portfolio_es_norm)`.
- **Strict / Tolerance Dominance (`compute_pareto_dominance`):**
  - Given `tol = pareto_dominance_tolerance >= 0` (`tol <= 1e-3`):
  - `A` dominates `B` iff `a_i >= b_i - tol` for every coordinate `i in 0..4` AND `a_j > b_j + tol` for at least one coordinate `j`.
  - Equal vectors never dominate one another (`a_j > a_j + tol` is always `False`).
- **Order-Independent Frontier Peeling (`assign_pareto_frontiers`):**
  - Canonicalizes IDs via `sorted(coords_by_id.keys())`, computes `dominated_by[cid]` across all pairs, and repeatedly peels currently undominated nodes (`Front 1`, `Front 2`, ...).
  - If `tol > 0` creates a non-acyclic dominance cycle (`>= 3` candidates where no undominated element remains), `assign_pareto_frontiers` rejects the run with `StrategyRankingError("...non-acyclic dominance cycle.")`.

---

## 5. Calibration Governance, Repository Empirical Reality & Composite Utility

1. **Absence of Empirical Calibration Data in Current Repository:**
   - The current OptionsLab repository contains **no historical NSE option/spot archive** and **no empirical walk-forward weight-calibration artifact** (`tests/fixtures/market_data/` contains only an instrument master snapshot).
   - OptionsLab never ships fabricated "empirically calibrated" optimization weights.
   - In non-live modes (`BACKTEST` / `RESEARCH_OFFLINE`), when `calibration_evidence is None` and `allow_provisional_fallback_when_calibration_unavailable=True`:
     - If caller leaves `weight_spec` at equal weights `0.20`, the run uses `CALIBRATION_UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT` (`is_empirically_calibrated=False`, `is_provisional=True`, warning `UNOPTIMIZED_EQUAL_WEIGHTS_PROVISIONAL`).
     - Caller-supplied non-equal weights without valid `calibration_evidence` are rejected with `UNAVAILABLE_CALIBRATION_ARTIFACT` / `StrategyRankingError` — preventing uncalibrated custom weights from masquerading as validated parameters.

2. **Strict Empirical Calibration Verification (`_validate_calibration_evidence`):**
   When `CalibrationEvidenceSpec` is provided, empirical certification (`EMPIRICALLY_CALIBRATED`, `is_empirically_calibrated=True`, `is_provisional=False`) is granted ONLY if ALL pass:
   - `weight_spec.calibration_status == WeightCalibrationStatus.WALK_FORWARD_CALIBRATED` and `calibration_evidence.as_of_utc <= context.as_of_utc`.
   - `is_synthetic_data == False`, `EpistemicOriginTag.SYNTHETIC_TEST` absent, observed origin present (`OBSERVED_L1` or `OBSERVED_EOD_SETTLEMENT`), `empirical_status == HISTORICAL_MARKET_DATA_EVALUATED`, and `validation_verdict == PASS`.
   - `eval_partition_role == FoldPartitionRole.VALIDATION` (`TRAIN`, `TEST`, and `LOCKED_HOLDOUT` are strictly rejected).
   - `ParameterSelectionHistory` passes anti-overfitting budget limits: `total_candidates_tested <= 25`, non-empty `validation_window_eval_counts` with every count `<= min(25, criterion.max_evaluations_per_validation_window)`, zero `VALIDATION_WINDOW_REUSED` warnings, `len(distinct_trial_cids) <= min(25, total_candidates_tested)`, no trials outside `(VALIDATION, TRAIN)`, an accepted `VALIDATION` winning trial matching `winning_candidate_id`, and exact match between `calibrated_weights_reference` and `weight_spec` (`<= 1e-12`).

3. **Composite Utility, Tie-Breaking & Weight Sensitivity:**
   - Within each frontier `Front f`, composite utility is computed directly in maximization coordinates:
     `U(c) = w_roc * z_0 + w_es * z_1 + w_unc * z_2 + w_liq * z_3 + w_pes * z_4`.
   - **Anchored Tie-Tolerance Clustering:** Candidates are initially ordered by `(-U(c), -net_roc_norm, tail_es_norm, liquidity_drag_norm, candidate_id)`. Any contiguous cluster whose utilities lie within `utility_tie_tolerance` of the **cluster anchor** (first member — preventing chaining drift across many small steps) is re-ordered deterministically by `(-net_roc_norm, tail_es_norm, liquidity_drag_norm, candidate_id)` (`tie_break_applied=True` when utility order changed or exact utility tie existed).
   - **Simplex Weight-Perturbation Sensitivity:** Each non-zero weight `w_i` is perturbed by `+/- weight_perturbation_pct` (default `0.20`), clipped to `[0, 1]`, and the remaining `other_sum = sum_{j != i} w_j` weights are rescaled proportionally so the weights always sum to `1`. Each candidate's `weight_sensitivity_rank_spread` (`max_rank - min_rank` across perturbed runs within its frontier) and `neighbor_min_gap` (computed against neighbors in `U`-sorted frontier order) determine `low_rank_separation`.
   - **Selection Gate (`select_only_pareto_efficient`):** By default (`True`), only Front 1 candidates up to `top_k` enter `selected` with `RecommendationStatus.SELECTED_RESEARCH_CANDIDATE`, while remaining Front 1 overflow or Front `>= 2` eligible candidates enter `alternatives` with explicit `SELECTION_CAPACITY_EXCEEDED` or `DOMINATED_PARETO_SUBOPTIMAL`.

---

## 6. Determinism, Examples & Known Limitations

### Valid Usage Example (`BACKTEST` / `RESEARCH_OFFLINE`)
```python
from decimal import Decimal
from strategy.models import StrategyRankingConfig
from strategy.ranking import rank_and_select_strategies

result = rank_and_select_strategies(
    context=market_context,
    candidates=generation_result,
    evaluations=evaluation_batch,
    portfolio_assessments=portfolio_batch,
    ranking_config=StrategyRankingConfig(top_k=3),
)
# result.is_provisional is True when no empirical calibration archive is supplied
```

### Failure Modes & Rejected Usage Examples
- Calling in `OperatingMode.LIVE_ANALYTICAL` with synthetic fixtures, proxy GBM metrics (`THEORETICAL_PROXY_GBM`), `require_non_synthetic_in_live=False`, or without valid historical validation calibration raises `StrategyDataProvenanceError` / `StrategyRankingError` or rejects every offending candidate (`SYNTHETIC_DATA_BLOCKED` / `UNVALIDATED_ML_FORECAST`).
- Supplying `CalibrationEvidenceSpec` evaluated on `FoldPartitionRole.TEST` or `LOCKED_HOLDOUT`, or with `> 25` trials in a validation window, fails calibration certification (`StrategyRankingError`).
- Passing a 3-candidate dominance cycle when `pareto_dominance_tolerance > 0` raises `StrategyRankingError`.

### Known Limitations
1. **No Live Empirical Calibration Weights:** Because zero historical NSE archives exist in the repository, calibration validation is verified programmatically on structurally valid `ParameterSelectionHistory` / `CalibrationEvidenceSpec` fixtures; real walk-forward NSE calibration requires historical data ingestion.
2. **Horizon Evaluation Granularity:** `require_uniform_evaluation_horizon=True` (default) enforces exact `ev.evaluation_horizon_days` comparability across eligible candidates; evaluating candidates across genuinely mixed horizons requires explicitly opting out (`require_uniform_evaluation_horizon=False`) and interpreting ROC comparisons cautiously.
3. **Portfolio Tail-Risk Scope:** Only the primary configured methodology (`primary_tail_risk_methodology`) contributes to `portfolio_es_norm`, and candidates without an explicit assessment (when `require_portfolio_assessment=False`) contribute `0` (`EvaluationMetricStatus.NOT_ASSESSED`) rather than estimating standalone portfolio incremental risk.

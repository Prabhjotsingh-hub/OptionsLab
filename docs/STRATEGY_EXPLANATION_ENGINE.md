# OptionsLab Phase 12.7 — Strategy Explanation Engine

## 1. Purpose & Design Boundary

`strategy/explainer.py` provides deterministic, audit-grade, **research-only** explanations for candidate strategy eligibility decisions, candidate rejections, and multi-objective Pareto ranking results produced by Phases 12.2–12.6 (`market_context`, `generator`, `evaluator`, `portfolio_overlay`, and `ranking`).

- **Strict epistemic honesty:** Every explanation record separates risk-neutral ($\mathbb{Q}$) pricing proxies from physical ($\mathbb{P}$) return distributions, never invents missing quantitative fields (`EvaluationExplanationSection`, `PortfolioOverlayExplanationSection`, `ParetoRankingExplanationSection`), and flags `is_synthetic=True` whenever any ancestor context, candidate, evaluation, portfolio impact, ML dependency, or ranking input originates from synthetic data (`EpistemicOriginTag.SYNTHETIC_TEST`).
- **Research-only governance:** Both `StrategyCandidateExplanation`, `StrategyRejectionExplanation`, and `StrategyExplanationReport` enforce `research_only=True` and `live_trading_authorized=False` at schema validation time. Calling any explanation entry point on synthetic artifacts under `OperatingMode.LIVE_ANALYTICAL` raises `StrategyDataProvenanceError`.
- **Stage 12.7 separation:** `strategy/explainer.py` does **not** import `strategy.validation` or `strategy.pipeline`, nor is it re-exported from `strategy/__init__.py` (deferred to Phase 12.8).

---

## 2. Public Enumerations & Contracts

Defined in `strategy/enums.py` and `strategy/models.py`:

- **Enumerations (`strategy/enums.py`):**
  - `ExplanationCompletenessStatus`: `COMPLETE`, `PARTIAL_UNAVAILABLE_UPSTREAM`, `INCOMPLETE_UNEXPLAINABLE`.
  - `DecisionRootCauseCategory`: `MARKET_CONTEXT`, `STRATEGY_CAPABILITY`, `LIQUIDITY_AND_EXECUTION`, `CAPITAL_AND_MARGIN`, `QUANTITATIVE_EVALUATION`, `PORTFOLIO_RISK`, `PARETO_RANKING_AND_SELECTION`, `PROVENANCE_AND_OPERATING_MODE`, `UPSTREAM_PIPELINE_REJECTION`.
- **Configuration & Section Contracts (`strategy/models.py`):**
  - `StrategyExplanationConfig`: `include_alternative_entries`, `include_prior_rejections`, `max_supporting_facts`, `max_assumptions`, `max_risk_factors`, `max_triggers`.
  - `EligibilityExplanationSection`: hard eligibility, portfolio compatibility, combined eligibility, primary root cause, evaluated gates, triggered `RejectionReasonCode`s, missing inputs.
  - `EvaluationExplanationSection`: explicit $\mathbb{P}$ vs $\mathbb{Q}$ fields (`physical_status`, `physical_source`, `expected_net_pnl`, `expected_net_roc`, `expected_return_over_es_99`, `risk_neutral_fair_value_proxy`, `expected_cost_drag`, `scenario_15x_net_ev`, `tail_es_99`, `capital_required`). Note: `COMPLETE` status rejects missing required quantitative values (`expected_net_pnl`, `tail_es_99`, `capital_required`).
  - `PortfolioOverlayExplanationSection`: `portfolio_assessed`, `portfolio_compatibility`, limit breach counts/names, `incremental_var_99`, `incremental_es_99`, `incremental_margin_required`. Unassessed portfolios cannot claim `COMPLETE` status.
  - `ParetoRankingExplanationSection`: `recommendation_status`, `selection_rank`, `overall_eligible_rank`, `pareto_frontier_level`, `weighted_utility_score`, `calibration_availability`, `is_empirically_calibrated`, `is_provisional`, dominance/frontier explanations.
- **Top-Level Explanation Artifacts:**
  - `StrategyCandidateExplanation`: per-candidate completeness, root cause, 4 section traces, bounded `supporting_evidence`, `key_assumptions`, `primary_risk_factors`, structured `invalidation_triggers`, provenance tags, and canonical `explanation_checksum_sha256`.
  - `StrategyRejectionExplanation`: machine-readable root-cause classification (`_classify_root_cause`), `triggered_codes`, observed vs threshold values, missing prerequisites, remediation hints, provenance (`family` optional for context-level rejections), and `explanation_checksum_sha256`.
  - `StrategyExplanationReport`: full report combining `selected_explanations`, `alternative_explanations`, `rejection_explanations`, calibration availability disclosure, deduped assumptions and warnings, and `report_checksum_sha256`.

---

## 3. Public Functions (`strategy/explainer.py`)

1. **`explain_candidate_decision(...) -> StrategyCandidateExplanation`**
   - Enforces cross-artifact `candidate_id` and `family` parity across `candidate`, `evaluation`, `portfolio_impact`, `eligibility`, `score`, `rejection`, and `target_entry`.
   - Enforces `market_context_id` / `market_context_checksum_sha256` parity across `context`, `evaluation`, and `portfolio_impact` (including when `context=None` and both `evaluation` and `portfolio_impact` are passed).
   - Builds deterministic triggers (L1 spread stress, net-EV break-even, horizon approach, bidirectional stress loss magnitude) bounded by `config.max_triggers`, and hashes all materialized fields into `explanation_checksum_sha256`.
2. **`explain_strategy_entry(entry, *, context=..., config=...) -> StrategyCandidateExplanation`**
   - Wraps `RankedStrategyEntry` directly with optional `MarketContextSnapshot` context consistency checks and full frontier peer comparison context (`all_entries`).
3. **`explain_strategy_rejection(rejection, *, as_of_utc=..., context=..., ...) -> StrategyRejectionExplanation`**
   - Explains context-level (`family=None`) and candidate-level rejections without guessing absent upstream inputs, propagates `fallback_is_synthetic` / `fallback_data_origins` / `operating_mode`, and enforces `LIVE_ANALYTICAL` non-synthetic rules.
4. **`explain_ranking_and_selection(ranking_result, *, context=None, config=None) -> StrategyExplanationReport`**
   - Explains selected candidates, optional alternatives, and optional prior rejections (propagating `ranking_result` provenance when `context=None`), aggregates provenance & warnings across children, and hashes all materialized report fields (`as_of_utc`, `market_context_id`, `market_context_checksum_sha256`, `calibration_availability`, `calibration_disclosure`, `system_assumptions_and_limitations`, `epistemic_warnings`, and child checksums) into `report_checksum_sha256`.

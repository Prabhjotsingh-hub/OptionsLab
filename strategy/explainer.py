"""OptionsLab Phase 12.7 Deterministic Strategy Explanation Engine.

Transforms upstream Stage 12.2-12.6 market context, eligibility, quantitative evaluation,
portfolio risk overlay, and Pareto ranking/selection artifacts into structured, traceable,
machine-readable explanations without ever fabricating missing data, conflating P and Q
probability measures, or claiming unverified empirical certainty.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from core.enums import BoundStatus
from strategy.enums import (
    CalibrationAvailabilityStatus,
    DecisionRootCauseCategory,
    EpistemicOriginTag,
    EvaluationMetricStatus,
    ExplanationCompletenessStatus,
    OperatingMode,
    PhysicalDistributionSource,
    PortfolioBreachTransition,
    PortfolioCompatibilityStatus,
    PortfolioConstraintStatus,
    RecommendationStatus,
    RejectionReasonCode,
    StrategyFamily,
    TriggerComparisonOperator,
    WeightCalibrationStatus,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyValidationError,
)
from strategy.models import (
    CandidateEligibilityDecision,
    EligibilityExplanationSection,
    EvaluationExplanationSection,
    InvalidationTrigger,
    MarketContextSnapshot,
    ParetoRankingExplanationSection,
    PortfolioImpactAssessment,
    PortfolioOverlayExplanationSection,
    RankedStrategyEntry,
    StrategyCandidateExplanation,
    StrategyCandidateSpec,
    StrategyEvaluationMetrics,
    StrategyExplanationConfig,
    StrategyExplanationReport,
    StrategyRankingAndSelectionResult,
    StrategyRejectionExplanation,
    StrategyRejectionRecord,
    StrategyScoreBreakdown,
    compute_strategy_sha256,
)

__all__ = [
    "explain_candidate_decision",
    "explain_ranking_and_selection",
    "explain_strategy_entry",
    "explain_strategy_rejection",
]

_ZERO = Decimal("0")

_ROOT_CAUSE_BY_CODE: dict[RejectionReasonCode, DecisionRootCauseCategory] = {
    RejectionReasonCode.SYNTHETIC_DATA_BLOCKED: (
        DecisionRootCauseCategory.PROVENANCE_AND_OPERATING_MODE
    ),
    RejectionReasonCode.INCOMPATIBLE_OPERATING_MODE: (
        DecisionRootCauseCategory.PROVENANCE_AND_OPERATING_MODE
    ),
    RejectionReasonCode.UNVALIDATED_ML_FORECAST: (
        DecisionRootCauseCategory.PROVENANCE_AND_OPERATING_MODE
    ),
    RejectionReasonCode.STALE_MARKET_DATA: DecisionRootCauseCategory.MARKET_CONTEXT,
    RejectionReasonCode.INVALID_MARKET_CONTEXT: DecisionRootCauseCategory.MARKET_CONTEXT,
    RejectionReasonCode.REGIME_ABSTAINED_OR_UNCERTAIN: DecisionRootCauseCategory.MARKET_CONTEXT,
    RejectionReasonCode.EX_DIVIDEND_CARRY_BLOCKED: DecisionRootCauseCategory.MARKET_CONTEXT,
    RejectionReasonCode.PHYSICAL_EXPIRY_WEEK_BLOCKED: DecisionRootCauseCategory.MARKET_CONTEXT,
    RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY: DecisionRootCauseCategory.STRATEGY_CAPABILITY,
    RejectionReasonCode.MISSING_CONTRACT_SPECIFICATION: (
        DecisionRootCauseCategory.STRATEGY_CAPABILITY
    ),
    RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY: (
        DecisionRootCauseCategory.STRATEGY_CAPABILITY
    ),
    RejectionReasonCode.INVALID_STRIKE_STRUCTURE: DecisionRootCauseCategory.STRATEGY_CAPABILITY,
    RejectionReasonCode.INVALID_EXPIRY_HORIZON: DecisionRootCauseCategory.STRATEGY_CAPABILITY,
    RejectionReasonCode.DUPLICATE_CANDIDATE: DecisionRootCauseCategory.STRATEGY_CAPABILITY,
    RejectionReasonCode.UNDEFINED_RISK_BLOCKED: DecisionRootCauseCategory.STRATEGY_CAPABILITY,
    RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE: (
        DecisionRootCauseCategory.LIQUIDITY_AND_EXECUTION
    ),
    RejectionReasonCode.SPREAD_EXCEEDS_THRESHOLD: (
        DecisionRootCauseCategory.LIQUIDITY_AND_EXECUTION
    ),
    RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY: (
        DecisionRootCauseCategory.LIQUIDITY_AND_EXECUTION
    ),
    RejectionReasonCode.FAILS_COST_FRICTION_STRESS: (
        DecisionRootCauseCategory.LIQUIDITY_AND_EXECUTION
    ),
    RejectionReasonCode.MISSING_SETTLEMENT_TYPE: DecisionRootCauseCategory.LIQUIDITY_AND_EXECUTION,
    RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE: (
        DecisionRootCauseCategory.CAPITAL_AND_MARGIN
    ),
    RejectionReasonCode.EXCEEDS_CAPITAL_OR_MARGIN: DecisionRootCauseCategory.CAPITAL_AND_MARGIN,
    RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL: DecisionRootCauseCategory.CAPITAL_AND_MARGIN,
    RejectionReasonCode.NEGATIVE_NET_EXPECTED_VALUE: (
        DecisionRootCauseCategory.QUANTITATIVE_EVALUATION
    ),
    RejectionReasonCode.MISSING_REQUIRED_RISK_DATA: (
        DecisionRootCauseCategory.QUANTITATIVE_EVALUATION
    ),
    RejectionReasonCode.RESOURCE_LIMIT_REACHED: DecisionRootCauseCategory.QUANTITATIVE_EVALUATION,
    RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH: DecisionRootCauseCategory.PORTFOLIO_RISK,
    RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH: DecisionRootCauseCategory.PORTFOLIO_RISK,
    RejectionReasonCode.PORTFOLIO_GREEK_BREACH: DecisionRootCauseCategory.PORTFOLIO_RISK,
    RejectionReasonCode.PORTFOLIO_STRESS_BREACH: DecisionRootCauseCategory.PORTFOLIO_RISK,
    RejectionReasonCode.PREEXISTING_PORTFOLIO_BREACH: DecisionRootCauseCategory.PORTFOLIO_RISK,
    RejectionReasonCode.DOMINATED_ON_RISK_RETURN: (
        DecisionRootCauseCategory.PARETO_RANKING_AND_SELECTION
    ),
    RejectionReasonCode.INCOMPATIBLE_OBJECTIVE_DOMAIN: (
        DecisionRootCauseCategory.PARETO_RANKING_AND_SELECTION
    ),
    RejectionReasonCode.UNAVAILABLE_CALIBRATION_ARTIFACT: (
        DecisionRootCauseCategory.PARETO_RANKING_AND_SELECTION
    ),
    RejectionReasonCode.SELECTION_CAPACITY_EXCEEDED: (
        DecisionRootCauseCategory.PARETO_RANKING_AND_SELECTION
    ),
}

_REMEDIATION_HINTS: dict[RejectionReasonCode, str] = {
    RejectionReasonCode.SYNTHETIC_DATA_BLOCKED: (
        "Supply strictly non-synthetic observed market feeds and empirical artifacts for "
        "LIVE_ANALYTICAL execution."
    ),
    RejectionReasonCode.INCOMPATIBLE_OPERATING_MODE: (
        "Ensure MarketContextSnapshot satisfies live-mode eligibility or run in "
        "HISTORICAL_BACKTEST / SYNTHETIC_RESEARCH."
    ),
    RejectionReasonCode.UNVALIDATED_ML_FORECAST: (
        "Provide empirically validated forecast outputs or non-proxy physical return series "
        "passing ValidationVerdict.PASS."
    ),
    RejectionReasonCode.STALE_MARKET_DATA: (
        "Refresh underlying quotes and option chains within configured StalenessPolicy bounds."
    ),
    RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE: (
        "Ensure every candidate leg has a valid two-sided positive bid/ask book."
    ),
    RejectionReasonCode.SPREAD_EXCEEDS_THRESHOLD: (
        "Require option strikes with relative bid-ask spread within max_relative_bid_ask_spread."
    ),
    RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY: (
        "Require L1 depth (bid/ask sizes > 0) rather than EOD settlement marks alone."
    ),
    RejectionReasonCode.NEGATIVE_NET_EXPECTED_VALUE: (
        "Strategy net expected ROC / 1.5x friction EV or POP failed configured viability gates."
    ),
    RejectionReasonCode.UNDEFINED_RISK_BLOCKED: (
        "Short straddles/strangles require explicit allow_undefined_risk=True and strict "
        "tail/gap-risk tolerances."
    ),
    RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH: (
        "Incremental VaR/ES exceeds configured portfolio tail-risk headroom."
    ),
    RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL: (
        "Available portfolio free cash after margin and CSP collateral falls below buffer."
    ),
    RejectionReasonCode.PREEXISTING_PORTFOLIO_BREACH: (
        "Resolve pre-existing portfolio limit breaches before adding non-reducing exposure."
    ),
    RejectionReasonCode.SELECTION_CAPACITY_EXCEEDED: (
        "Candidate remained eligible on Pareto frontier but fell outside top_k utility cut-off."
    ),
    RejectionReasonCode.DOMINATED_ON_RISK_RETURN: (
        "Candidate lies on Pareto Front >= 2 while select_only_pareto_efficient=True."
    ),
}


def _dedupe_strs(items: Sequence[str], *, limit: int) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        txt = raw.strip()
        if not txt or txt in seen:
            continue
        seen.add(txt)
        out.append(txt[:512])
        if len(out) >= limit:
            break
    return tuple(out)


def _classify_root_cause(codes: Sequence[RejectionReasonCode]) -> DecisionRootCauseCategory:
    for code in codes:
        if code in _ROOT_CAUSE_BY_CODE:
            return _ROOT_CAUSE_BY_CODE[code]
    return DecisionRootCauseCategory.UPSTREAM_PIPELINE_REJECTION


def _build_eligibility_section(
    *,
    eligibility: CandidateEligibilityDecision | None,
    rejection: StrategyRejectionRecord | None,
    evaluation: StrategyEvaluationMetrics | None,
    portfolio_impact: PortfolioImpactAssessment | None,
) -> EligibilityExplanationSection:
    gates = [
        "operating_mode_and_provenance_gate",
        "market_context_causality_and_freshness_gate",
        "structural_capability_and_undefined_risk_gate",
        "evaluation_completeness_and_viability_gate",
        "friction_15x_survival_gate",
        "portfolio_compatibility_and_breach_gate",
    ]
    missing: list[str] = []
    if evaluation is None:
        missing.append("StrategyEvaluationMetrics unavailable or omitted")
    elif evaluation.physical_status not in (
        EvaluationMetricStatus.AVAILABLE,
        EvaluationMetricStatus.DEGRADED_PROXY,
    ):
        missing.append(
            f"Physical distribution metrics unavailable (status={evaluation.physical_status.value})"
        )
    if portfolio_impact is None or not portfolio_impact.portfolio_assessed:
        missing.append("PortfolioImpactAssessment unassessed or omitted")

    if eligibility is not None:
        codes = list(eligibility.eligibility_reasons) + list(eligibility.portfolio_reasons)
        if rejection is not None and rejection.reason_code not in codes:
            codes.append(rejection.reason_code)
        root_cause = (
            _classify_root_cause(codes)
            if not eligibility.overall_eligible and codes
            else DecisionRootCauseCategory.PARETO_RANKING_AND_SELECTION
        )
        if eligibility.overall_eligible:
            summary = (
                "Candidate passed all hard upstream, quantitative viability, and portfolio "
                "compatibility gates."
            )
        else:
            code_txt = ", ".join(c.value for c in codes) if codes else "missing upstream inputs"
            summary = f"Candidate failed eligibility ({root_cause.value}): {code_txt}."
        return EligibilityExplanationSection(
            hard_eligible=eligibility.hard_eligible,
            portfolio_compatible=eligibility.portfolio_compatible,
            overall_eligible=eligibility.overall_eligible,
            decision_root_cause=root_cause,
            gates_evaluated=tuple(gates),
            triggered_rejection_codes=tuple(dict.fromkeys(codes)),
            missing_or_unavailable_inputs=tuple(missing),
            summary=summary[:512],
        )

    if rejection is not None:
        root_cause = _classify_root_cause((rejection.reason_code,))
        is_port = root_cause == DecisionRootCauseCategory.PORTFOLIO_RISK
        return EligibilityExplanationSection(
            hard_eligible=is_port,
            portfolio_compatible=not is_port,
            overall_eligible=False,
            decision_root_cause=root_cause,
            gates_evaluated=tuple(gates),
            triggered_rejection_codes=(rejection.reason_code,),
            missing_or_unavailable_inputs=tuple(missing),
            summary=(
                f"Candidate rejected under {rejection.reason_code.value} "
                f"({root_cause.value}): {rejection.detail}"
            )[:512],
        )

    # Partial decision with neither CandidateEligibilityDecision nor rejection record
    if "StrategyEvaluationMetrics unavailable or omitted" not in missing:
        pass
    if "CandidateEligibilityDecision omitted" not in missing:
        missing.insert(0, "CandidateEligibilityDecision omitted")
    return EligibilityExplanationSection(
        hard_eligible=False,
        portfolio_compatible=False,
        overall_eligible=False,
        decision_root_cause=DecisionRootCauseCategory.UPSTREAM_PIPELINE_REJECTION,
        gates_evaluated=tuple(gates),
        triggered_rejection_codes=(),
        missing_or_unavailable_inputs=tuple(missing),
        summary=(
            "Eligibility status cannot be verified because CandidateEligibilityDecision and "
            "StrategyRejectionRecord are missing."
        ),
    )


def _format_bound_desc(bound: BoundStatus, amount: Decimal | None, *, is_profit: bool) -> str:
    if bound == BoundStatus.UNLIMITED:
        return (
            "UNLIMITED upside theoretical potential"
            if is_profit
            else "UNLIMITED loss exposure (tail risk unbounded on upside spot rally)"
        )
    if amount is None:
        return f"BOUNDED ({bound.value}; exact monetary bound unavailable)"
    return f"{amount} ({bound.value})"


def _build_evaluation_section(
    *,
    evaluation: StrategyEvaluationMetrics | None,
) -> EvaluationExplanationSection:
    measure_note = (
        "Risk-neutral pricing measure (Q) computes fair option mark-to-market values and "
        "N(+/-d2) ITM proxy only; Physical measure (P) estimates forward net expected P&L, "
        "probability of profit (POP_P), and VaR/ES after execution friction and exercise STT."
    )
    if evaluation is None:
        return EvaluationExplanationSection(
            status=ExplanationCompletenessStatus.INCOMPLETE_UNEXPLAINABLE,
            measure_distinction_statement=measure_note,
            unavailable_fields=("StrategyEvaluationMetrics",),
            limitations=(
                "No StrategyEvaluationMetrics artifact was supplied; quantitative EV, POP_P, "
                "VaR/ES, and execution friction cannot be explained.",
            ),
            summary="Quantitative evaluation unavailable: no StrategyEvaluationMetrics supplied.",
        )

    unavail: list[str] = []
    limits: list[str] = list(evaluation.assumptions_notes)
    if evaluation.physical_status not in (
        EvaluationMetricStatus.AVAILABLE,
        EvaluationMetricStatus.DEGRADED_PROXY,
    ):
        unavail.extend(
            [
                "physical_expected_net_pnl",
                "physical_return_on_capital",
                "physical_probability_of_profit",
                "physical_var_95",
                "physical_es_95",
            ]
        )
    if evaluation.risk_neutral_itm_proxy is None:
        unavail.append("risk_neutral_itm_proxy")
    if evaluation.model_disagreement_pnl_impact is None:
        unavail.append("model_disagreement_pnl_impact")

    if evaluation.physical_source == PhysicalDistributionSource.THEORETICAL_PROXY_GBM:
        limits.append(
            "Physical forward returns used THEORETICAL_PROXY_GBM fallback (non-ML baseline; "
            "not empirically calibrated)."
        )
    elif evaluation.physical_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE:
        limits.append(
            "Physical forward distribution is DEGRADED_UNAVAILABLE; no synthetic zero was "
            "substituted for EV, POP_P, or VaR/ES."
        )

    max_p_desc = _format_bound_desc(
        evaluation.capital_and_risk.max_profit_bound,
        evaluation.capital_and_risk.max_profit_amount,
        is_profit=True,
    )
    max_l_desc = _format_bound_desc(
        evaluation.capital_and_risk.max_loss_bound,
        evaluation.capital_and_risk.max_loss_magnitude,
        is_profit=False,
    )
    greeks_note = (
        f"Portfolio Greeks ({evaluation.currency}): delta={evaluation.greeks.net_delta}, "
        f"gamma={evaluation.greeks.net_gamma}, theta={evaluation.greeks.net_theta}, "
        f"vega={evaluation.greeks.net_vega}."
    )
    stress_note = (
        f"Scenario grid evaluated {evaluation.scenario_grid.point_count} points across "
        f"{evaluation.evaluation_horizon_days}D horizon; practical gap stress loss="
        f"{evaluation.capital_and_risk.practical_gap_loss_magnitude} {evaluation.currency}."
    )

    core_missing = any(
        x is None
        for x in (
            evaluation.physical_expected_net_pnl,
            evaluation.physical_return_on_capital,
            evaluation.physical_probability_of_profit,
            evaluation.physical_var_95,
            evaluation.physical_es_95,
            evaluation.costs.expected_total_round_trip_cost,
        )
    )
    if (
        evaluation.physical_status
        not in (EvaluationMetricStatus.AVAILABLE, EvaluationMetricStatus.DEGRADED_PROXY)
        or evaluation.physical_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE
        or core_missing
    ):
        comp_status = ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
        core_unavail = tuple(
            f
            for f in (
                "physical_expected_net_pnl",
                "physical_return_on_capital",
                "physical_probability_of_profit",
                "physical_var_95",
                "physical_es_95",
                "expected_total_round_trip_cost",
            )
            if f in unavail
        ) or ("physical_distribution_unavailable",)
        summary = (
            f"Partial quantitative explanation ({evaluation.physical_status.value}): physical EV/"
            f"POP/VaR/ES unavailable under source={evaluation.physical_source.value}."
        )
    else:
        comp_status = ExplanationCompletenessStatus.COMPLETE
        core_unavail = ()
        summary = (
            f"{evaluation.family.value} evaluated over {evaluation.evaluation_horizon_days}D under "
            f"{evaluation.physical_source.value} ({evaluation.physical_status.value}): "
            f"net EV={evaluation.physical_expected_net_pnl} {evaluation.currency}, "
            f"ROC={evaluation.physical_return_on_capital}, "
            f"POP_P={evaluation.physical_probability_of_profit}, "
            f"ES95={evaluation.physical_es_95}."
        )

    return EvaluationExplanationSection(
        status=comp_status,
        physical_status=evaluation.physical_status,
        physical_source=evaluation.physical_source,
        evaluation_horizon_days=evaluation.evaluation_horizon_days,
        is_terminal_expiry_evaluation=evaluation.is_terminal_expiry_evaluation,
        currency=evaluation.currency,
        expected_net_pnl=evaluation.physical_expected_net_pnl,
        expected_return_on_capital=evaluation.physical_return_on_capital,
        probability_of_profit_p=evaluation.physical_probability_of_profit,
        risk_neutral_itm_proxy=evaluation.risk_neutral_itm_proxy,
        measure_distinction_statement=measure_note,
        max_profit_description=max_p_desc[:512],
        max_loss_description=max_l_desc[:512],
        var_95=evaluation.physical_var_95,
        es_95=evaluation.physical_es_95,
        var_99=evaluation.physical_var_99,
        es_99=evaluation.physical_es_99,
        model_uncertainty_band=evaluation.forecast_uncertainty_pnl_band,
        expected_round_trip_cost=evaluation.costs.expected_total_round_trip_cost,
        stress_15x_friction_cost=evaluation.costs.stress_15x_friction_cost,
        capital_required=evaluation.capital_and_risk.capital_required,
        initial_margin_required=evaluation.capital_and_risk.initial_margin_required,
        practical_gap_loss_magnitude=evaluation.capital_and_risk.practical_gap_loss_magnitude,
        greeks_summary_note=greeks_note[:512],
        stress_scenario_note=stress_note[:512],
        unavailable_fields=core_unavail,
        limitations=_dedupe_strs(limits, limit=32),
        summary=summary[:512],
    )


def _build_portfolio_section(
    *,
    portfolio_impact: PortfolioImpactAssessment | None,
) -> PortfolioOverlayExplanationSection:
    if portfolio_impact is None or not portfolio_impact.portfolio_assessed:
        pid = portfolio_impact.portfolio_id if portfolio_impact is not None else None
        unavail_msgs = ["portfolio_not_supplied_or_unassessed"]
        if portfolio_impact is not None and portfolio_impact.unavailable_checks:
            unavail_msgs.extend(portfolio_impact.unavailable_checks)
        return PortfolioOverlayExplanationSection(
            status=ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM,
            portfolio_assessed=False,
            compatibility_status=PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO,
            overall_limit_status=PortfolioConstraintStatus.NOT_APPLICABLE,
            portfolio_id=pid,
            risk_direction_summary="UNASSESSED: No active portfolio snapshot supplied.",
            unavailable_checks=_dedupe_strs(unavail_msgs, limit=32),
            summary=(
                "Portfolio risk overlay was not assessed (NOT_ASSESSED_NO_PORTFOLIO); portfolio "
                "incremental VaR/ES and limit checks are unavailable."
            ),
        )

    assert portfolio_impact.baseline_exposure is not None
    assert portfolio_impact.pro_forma_exposure is not None
    assert portfolio_impact.exposure_delta is not None

    pm = portfolio_impact.primary_tail_risk_methodology
    inc_es = (
        portfolio_impact.tail_risk_by_method[pm].incremental_es_base
        if pm is not None and pm in portfolio_impact.tail_risk_by_method
        else None
    )
    breached = tuple(
        f"{lc.limit_name} [{lc.transition.value}]"
        for lc in portfolio_impact.limit_checks
        if lc.pro_forma_breached or lc.blocks_candidate
    )
    mitigated = tuple(
        f"{lc.limit_name} [{lc.transition.value}]"
        for lc in portfolio_impact.limit_checks
        if lc.transition
        in (
            PortfolioBreachTransition.REDUCES_EXISTING_BREACH,
            PortfolioBreachTransition.RESOLVED_EXISTING_BREACH,
        )
    )
    if inc_es is not None:
        if inc_es < _ZERO:
            risk_dir = f"REDUCES_RISK: Pro-forma {pm.value if pm else 'tail'} ES delta={inc_es}."
        elif inc_es > _ZERO:
            risk_dir = f"INCREASES_RISK: Pro-forma {pm.value if pm else 'tail'} ES delta=+{inc_es}."
        else:
            risk_dir = "UNCHANGED_TAIL_ES: Zero incremental tail ES change."
    else:
        dd = portfolio_impact.exposure_delta.delta_dollar_delta_base
        if abs(portfolio_impact.pro_forma_exposure.dollar_delta_base) < abs(
            portfolio_impact.baseline_exposure.dollar_delta_base
        ):
            risk_dir = f"REDUCES_DELTA_EXPOSURE: incremental dollar delta={dd}."
        elif dd != _ZERO or portfolio_impact.exposure_delta.delta_vega_base != _ZERO:
            risk_dir = (
                f"ALTERS_GREEK_EXPOSURE: delta_dollar_delta={dd}, "
                f"delta_vega={portfolio_impact.exposure_delta.delta_vega_base}."
            )
        else:
            risk_dir = "UNCHANGED_EXPOSURE: No incremental Greeks shift detected."

    unavail_list = tuple(portfolio_impact.unavailable_checks)
    sec_status = (
        ExplanationCompletenessStatus.COMPLETE
        if not unavail_list
        else ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
    )
    summary = (
        f"Portfolio '{portfolio_impact.portfolio_id}': status="
        f"{portfolio_impact.compatibility_status.value}, limit_status="
        f"{portfolio_impact.overall_limit_status.value}, {risk_dir}"
    )
    return PortfolioOverlayExplanationSection(
        status=sec_status,
        portfolio_assessed=True,
        compatibility_status=portfolio_impact.compatibility_status,
        overall_limit_status=portfolio_impact.overall_limit_status,
        portfolio_id=portfolio_impact.portfolio_id,
        baseline_equity_base=portfolio_impact.baseline_exposure.portfolio_equity_base,
        pro_forma_equity_base=portfolio_impact.pro_forma_exposure.portfolio_equity_base,
        delta_dollar_delta_base=portfolio_impact.exposure_delta.delta_dollar_delta_base,
        delta_vega_base=portfolio_impact.exposure_delta.delta_vega_base,
        primary_tail_risk_methodology=pm,
        incremental_es_base=inc_es,
        risk_direction_summary=risk_dir[:512],
        breached_limits=breached[:64],
        mitigated_or_resolved_breaches=mitigated[:64],
        unavailable_checks=unavail_list[:64],
        summary=summary[:512],
    )


def _describe_non_dominance_pair(
    target: RankedStrategyEntry, peer: RankedStrategyEntry
) -> str | None:
    t_map = {
        r.objective_name: r.normalized_value for r in target.score.objectives.objective_records
    }
    p_map = {r.objective_name: r.normalized_value for r in peer.score.objectives.objective_records}
    better_in: list[str] = []
    worse_in: list[str] = []
    for name in (
        "net_roc_norm",
        "tail_es_norm",
        "model_uncertainty_norm",
        "liquidity_drag_norm",
        "portfolio_es_norm",
    ):
        tv = t_map.get(name)
        pv = p_map.get(name)
        if tv is None or pv is None:
            continue
        if name == "net_roc_norm":
            if tv > pv:
                better_in.append(f"{name} ({tv} > {pv})")
            elif tv < pv:
                worse_in.append(f"{name} ({tv} < {pv})")
        else:
            if tv < pv:
                better_in.append(f"{name} ({tv} < {pv})")
            elif tv > pv:
                worse_in.append(f"{name} ({tv} > {pv})")
    if peer.candidate.candidate_id in target.score.dominated_by_ids:
        return (
            f"Dominated by '{peer.candidate.candidate_id}' where peer is strictly/weakly "
            f"better across objectives ({', '.join(worse_in) or 'tolerance band'})."
        )
    if target.candidate.candidate_id in peer.score.dominated_by_ids:
        return (
            f"Dominates '{peer.candidate.candidate_id}' across objectives "
            f"({', '.join(better_in) or 'tolerance band'})."
        )
    if better_in and worse_in:
        return (
            f"Incomparable (non-dominated) vs '{peer.candidate.candidate_id}': better on "
            f"{', '.join(better_in[:2])}; worse on {', '.join(worse_in[:2])}."
        )
    return None


def _build_ranking_section(
    *,
    score: StrategyScoreBreakdown | None,
    recommendation_status: RecommendationStatus,
    selection_rank: int | None,
    overall_eligible_rank: int | None,
    calibration_availability: CalibrationAvailabilityStatus,
    all_entries: Sequence[RankedStrategyEntry] = (),
    target_entry: RankedStrategyEntry | None = None,
) -> ParetoRankingExplanationSection:
    if score is None:
        is_cal = calibration_availability == CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
        return ParetoRankingExplanationSection(
            status=ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM,
            recommendation_status=recommendation_status,
            calibration_availability=calibration_availability,
            is_empirically_calibrated=is_cal,
            is_provisional=not is_cal,
            dominance_notes=(
                "Candidate was not scored in Pareto ranking (missing StrategyScoreBreakdown).",
            ),
            summary=(
                f"Ranking placement unavailable for status {recommendation_status.value}; "
                "candidate did not enter Pareto frontier scoring."
            ),
        )

    obj_notes = tuple(
        (
            f"{rec.objective_name} [{rec.direction.value}] ({rec.status.value}): "
            f"raw={rec.raw_value}, normalized={rec.normalized_value}, "
            f"pareto_coord={rec.pareto_coordinate}, weight={rec.weight}"
        )[:512]
        for rec in score.objectives.objective_records
    )

    dom_notes: list[str] = [
        f"Assigned Pareto Front {score.pareto_front_rank} "
        f"(pareto_efficient={score.is_pareto_efficient}; "
        f"domain={score.objectives.comparable_domain_key})."
    ]
    if score.dominated_by_ids:
        dom_notes.append(f"Strictly dominated by: {', '.join(score.dominated_by_ids)}.")
    else:
        dom_notes.append("Non-dominated across all 5 objectives within Front 1.")
    if score.dominates_ids:
        dom_notes.append(f"Strictly dominates: {', '.join(score.dominates_ids)}.")
    if target_entry is not None and all_entries:
        for peer in all_entries:
            if peer.candidate.candidate_id == target_entry.candidate.candidate_id:
                continue
            cmp_note = _describe_non_dominance_pair(target_entry, peer)
            if cmp_note is not None:
                dom_notes.append(cmp_note)
            if len(dom_notes) >= 12:
                break

    cal_label = (
        "empirically calibrated (walk-forward validation fold certified)"
        if score.is_empirically_calibrated
        else f"provisional ({score.calibration_availability.value}; uncalibrated weights)"
    )
    tie_note = "tie-break applied" if score.tie_break_applied else "no tie-break required"
    sep_note = "LOW_RANK_SEPARATION warning active" if score.low_rank_separation else "rank stable"
    summary = (
        f"Status={recommendation_status.value}, Front={score.pareto_front_rank}, "
        f"utility={score.composite_utility}, spread={score.weight_sensitivity_rank_spread} "
        f"({sep_note}; {tie_note}; weights={cal_label})."
    )
    return ParetoRankingExplanationSection(
        status=ExplanationCompletenessStatus.COMPLETE,
        recommendation_status=recommendation_status,
        pareto_front_rank=score.pareto_front_rank,
        is_pareto_efficient=score.is_pareto_efficient,
        selection_rank=selection_rank,
        overall_eligible_rank=overall_eligible_rank,
        composite_utility=score.composite_utility,
        comparable_domain_key=score.objectives.comparable_domain_key,
        calibration_availability=score.calibration_availability,
        is_empirically_calibrated=score.is_empirically_calibrated,
        is_provisional=score.is_provisional,
        tie_break_applied=score.tie_break_applied,
        weight_sensitivity_rank_spread=score.weight_sensitivity_rank_spread,
        low_rank_separation=score.low_rank_separation,
        objective_explanations=obj_notes,
        dominance_notes=_dedupe_strs(dom_notes, limit=16),
        summary=summary[:512],
    )


def _build_invalidation_triggers(
    *,
    candidate: StrategyCandidateSpec | None,
    evaluation: StrategyEvaluationMetrics | None,
    max_triggers: int,
) -> tuple[InvalidationTrigger, ...]:
    triggers: list[InvalidationTrigger] = []
    if evaluation is not None and evaluation.payoff_report is not None:
        bes = tuple(sorted(evaluation.payoff_report.break_even.break_even_prices))
        if len(bes) == 2 and bes[0] < bes[1]:
            triggers.append(
                InvalidationTrigger(
                    trigger_id="trig_breakeven_range",
                    metric_name="underlying_spot_at_expiry",
                    operator=TriggerComparisonOperator.OUTSIDE_RANGE,
                    threshold_lower=bes[0],
                    threshold_upper=bes[1],
                    expected_direction_description=(
                        f"Invalidate credit/range thesis if spot exits break-even interval "
                        f"[{bes[0]}, {bes[1]}]."
                    ),
                )
            )
        elif len(bes) == 1:
            op = (
                TriggerComparisonOperator.LT
                if (evaluation.greeks.net_delta >= _ZERO)
                else TriggerComparisonOperator.GT
            )
            triggers.append(
                InvalidationTrigger(
                    trigger_id="trig_single_breakeven",
                    metric_name="underlying_spot_at_expiry",
                    operator=op,
                    threshold_lower=(bes[0] if op == TriggerComparisonOperator.LT else None),
                    threshold_upper=(bes[0] if op == TriggerComparisonOperator.GT else None),
                    expected_direction_description=(
                        f"Invalidate directional thesis if expiry spot breaches break-even "
                        f"{bes[0]} ({op.value})."
                    ),
                )
            )

    if evaluation is not None and evaluation.physical_expected_net_pnl is not None:
        triggers.append(
            InvalidationTrigger(
                trigger_id="trig_net_ev_non_positive",
                metric_name="recomputed_physical_net_expected_roc",
                operator=TriggerComparisonOperator.LE,
                threshold_upper=_ZERO,
                expected_direction_description=(
                    "Invalidate analytical case if refreshed physical expected ROC turns <= 0."
                ),
            )
        )

    if evaluation is not None and evaluation.evaluation_horizon_days > 1:
        triggers.append(
            InvalidationTrigger(
                trigger_id="trig_horizon_expiry_approach",
                metric_name="remaining_evaluation_horizon_days",
                operator=TriggerComparisonOperator.LE,
                threshold_upper=Decimal("1"),
                expected_direction_description=(
                    "Re-evaluate prior to front-expiry / horizon boundary (<= 1 day left)."
                ),
            )
        )

    if candidate is not None and evaluation is not None:
        triggers.append(
            InvalidationTrigger(
                trigger_id="trig_gap_loss_threshold",
                metric_name="mark_to_market_loss_magnitude",
                operator=TriggerComparisonOperator.GE,
                threshold_lower=evaluation.capital_and_risk.practical_gap_loss_magnitude,
                expected_direction_description=(
                    f"Breaches modeled bidirectional stress loss threshold of "
                    f"{evaluation.capital_and_risk.practical_gap_loss_magnitude} "
                    f"{evaluation.currency}."
                ),
            )
        )
    return tuple(triggers[:max_triggers])


def explain_candidate_decision(
    *,
    candidate_id: str,
    family: StrategyFamily,
    context: MarketContextSnapshot | None = None,
    candidate: StrategyCandidateSpec | None = None,
    evaluation: StrategyEvaluationMetrics | None = None,
    portfolio_impact: PortfolioImpactAssessment | None = None,
    eligibility: CandidateEligibilityDecision | None = None,
    score: StrategyScoreBreakdown | None = None,
    recommendation_status: RecommendationStatus | None = None,
    overall_eligible_rank: int | None = None,
    selection_rank: int | None = None,
    rejection: StrategyRejectionRecord | None = None,
    all_entries: Sequence[RankedStrategyEntry] = (),
    target_entry: RankedStrategyEntry | None = None,
    config: StrategyExplanationConfig | None = None,
) -> StrategyCandidateExplanation:
    """Build deterministic, evidence-grounded explanation for an eligible or partial decision."""
    cfg = StrategyExplanationConfig() if config is None else config
    if not isinstance(cfg, StrategyExplanationConfig):
        raise StrategyValidationError("config must be a StrategyExplanationConfig instance.")

    # Cross-artifact identity parity guards
    for art_name, art in (
        ("candidate", candidate),
        ("evaluation", evaluation),
        ("portfolio_impact", portfolio_impact),
        ("eligibility", eligibility),
        ("score", score),
        ("rejection", rejection),
    ):
        if art is None:
            continue
        if art.candidate_id != candidate_id:
            raise StrategyValidationError(
                f"{art_name}.candidate_id '{art.candidate_id}' mismatches '{candidate_id}'."
            )
        if art.family is not None and art.family != family:
            raise StrategyValidationError(
                f"{art_name}.family '{art.family.value}' mismatches '{family.value}'."
            )
    if target_entry is not None and (
        target_entry.candidate.candidate_id != candidate_id
        or target_entry.candidate.family != family
    ):
        raise StrategyValidationError(
            "target_entry candidate_id/family mismatches explain_candidate_decision arguments."
        )

    elig_sec = _build_eligibility_section(
        eligibility=eligibility,
        rejection=rejection,
        evaluation=evaluation,
        portfolio_impact=portfolio_impact,
    )
    eval_sec = _build_evaluation_section(evaluation=evaluation)
    port_sec = _build_portfolio_section(portfolio_impact=portfolio_impact)

    eff_rec_status = recommendation_status
    if eff_rec_status is None:
        eff_rec_status = (
            RecommendationStatus.REJECTED_FILTERED
            if rejection is not None or not elig_sec.overall_eligible
            else RecommendationStatus.ABSTAINED_INSUFFICIENT_EVIDENCE
        )

    cal_avail = (
        score.calibration_availability
        if score is not None
        else CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT
    )
    rank_sec = _build_ranking_section(
        score=score,
        recommendation_status=eff_rec_status,
        selection_rank=selection_rank,
        overall_eligible_rank=overall_eligible_rank,
        calibration_availability=cal_avail,
        all_entries=all_entries,
        target_entry=target_entry,
    )

    if eval_sec.status == ExplanationCompletenessStatus.INCOMPLETE_UNEXPLAINABLE or (
        not elig_sec.overall_eligible and evaluation is None and rejection is None
    ):
        overall_comp = ExplanationCompletenessStatus.INCOMPLETE_UNEXPLAINABLE
    elif (
        eval_sec.status != ExplanationCompletenessStatus.COMPLETE
        or rank_sec.status != ExplanationCompletenessStatus.COMPLETE
        or (
            port_sec.portfolio_assessed
            and port_sec.status != ExplanationCompletenessStatus.COMPLETE
        )
    ):
        overall_comp = ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
    else:
        overall_comp = ExplanationCompletenessStatus.COMPLETE

    # Provenance and context attribution
    origins: set[EpistemicOriginTag] = set()
    is_synth = False
    ctx_id = context.context_id if context is not None else "unknown_context"
    ctx_sha = context.context_checksum_sha256 if context is not None else ("0" * 64)
    as_of = context.as_of_utc if context is not None else None
    if context is not None:
        origins.update(context.provenance.data_origins)
        if context.provenance.is_synthetic:
            is_synth = True
    if candidate is not None:
        origins.update(candidate.data_origins)
        if candidate.is_synthetic:
            is_synth = True
    if evaluation is not None:
        origins.update(evaluation.data_origins)
        if evaluation.is_synthetic:
            is_synth = True
        if context is None:
            ctx_id = evaluation.market_context_id
            ctx_sha = evaluation.market_context_checksum_sha256
            as_of = evaluation.as_of_utc
        elif (
            evaluation.market_context_id != ctx_id
            or evaluation.market_context_checksum_sha256 != ctx_sha
        ):
            raise StrategyContextError(
                f"Evaluation context '{evaluation.market_context_id}' mismatches '{ctx_id}'."
            )
    if portfolio_impact is not None:
        origins.update(portfolio_impact.data_origins)
        if portfolio_impact.is_synthetic:
            is_synth = True
        if as_of is not None:
            if (
                portfolio_impact.market_context_id != ctx_id
                or portfolio_impact.market_context_checksum_sha256 != ctx_sha
            ):
                raise StrategyContextError(
                    f"Portfolio impact context '{portfolio_impact.market_context_id}' "
                    f"mismatches '{ctx_id}'."
                )
        else:
            ctx_id = portfolio_impact.market_context_id
            ctx_sha = portfolio_impact.market_context_checksum_sha256
            as_of = portfolio_impact.as_of_utc
    if not origins:
        origins.add(EpistemicOriginTag.DERIVED_ANALYTICS)
    if is_synth:
        origins.add(EpistemicOriginTag.SYNTHETIC_TEST)
    if context is not None and context.operating_mode == OperatingMode.LIVE_ANALYTICAL and is_synth:
        raise StrategyDataProvenanceError(
            "LIVE_ANALYTICAL explanation forbids synthetic candidate/evaluation/portfolio inputs."
        )
    if as_of is None:
        raise StrategyContextError(
            "Explanation requires at least one timestamped context, evaluation, or portfolio "
            "artifact."
        )

    evidence: list[str] = [elig_sec.summary, eval_sec.summary, port_sec.summary, rank_sec.summary]
    if context is not None and context.regime_result is not None:
        reg_lbl = (
            context.regime_result.canonical_label.value
            if context.regime_result.canonical_label is not None
            else "UNAVAILABLE"
        )
        evidence.append(
            f"Regime: {reg_lbl} (is_forward_filtered={context.regime_result.is_forward_filtered})."
        )
    if context is not None and context.volatility_summary is not None:
        vs = context.volatility_summary
        evidence.append(
            f"Volatility context: spot={context.spot_price} {vs.currency}, "
            f"20D HV={vs.trailing_hv_20d}, call_atm_iv={vs.atm_iv_call}, "
            f"put_atm_iv={vs.atm_iv_put}."
        )

    assumptions: list[str] = list(eval_sec.limitations)
    assumptions.append(
        "Zero-dividend BSM (q=0, ACT/365) used for theoretical valuation and Greeks."
    )
    if rank_sec.is_provisional:
        assumptions.append(
            "Provisional ranking weights used due to absence of empirical calibration archive."
        )
    assumptions.append(
        "Analytical research explanation only; never represents empirical profitability proof or "
        "live trading instruction."
    )

    risks: list[str] = []
    if evaluation is not None:
        risks.append(f"Max profit: {eval_sec.max_profit_description}.")
        risks.append(f"Max loss: {eval_sec.max_loss_description}.")
        risks.append(
            "Bidirectional stress gap loss="
            f"{evaluation.capital_and_risk.practical_gap_loss_magnitude}."
        )
        if evaluation.physical_es_95 is not None:
            risks.append(
                f"Physical 95% VaR={evaluation.physical_var_95}, ES={evaluation.physical_es_95}."
            )
    if port_sec.breached_limits:
        risks.append(f"Portfolio breaches: {', '.join(port_sec.breached_limits)}.")

    cost_notes: list[str] = []
    if candidate is not None:
        cost_notes.append(
            f"Liquidity status={candidate.liquidity_status.value}, "
            f"margin status={candidate.margin_status.value}, "
            f"entry fees={candidate.total_entry_transaction_cost}, "
            f"entry slippage={candidate.estimated_entry_slippage_cost}."
        )
    if evaluation is not None:
        cost_notes.append(
            f"Round-trip friction={evaluation.costs.expected_total_round_trip_cost}, "
            f"1.5x stressed friction={evaluation.costs.stress_15x_friction_cost}, "
            f"expected LONG ITM exercise STT={evaluation.costs.expected_long_itm_exercise_stt}."
        )

    warnings: list[str] = []
    if is_synth:
        warnings.append(
            "SYNTHETIC_FIXTURE_ONLY: Derived from synthetic data; never valid for live analytical "
            "or empirical claims."
        )
    if rank_sec.is_provisional:
        warnings.append(
            "PROVISIONAL_WEIGHTS: Equal or unoptimized weights used; not empirically calibrated."
        )
    if rank_sec.low_rank_separation:
        warnings.append(
            "LOW_RANK_SEPARATION: Candidate ranking order shifted under simplex weight "
            "perturbation or lies within neighbor separation threshold."
        )
    if evaluation is not None:
        warnings.extend(evaluation.warnings)
    if portfolio_impact is not None:
        warnings.extend(portfolio_impact.warnings)

    triggers = _build_invalidation_triggers(
        candidate=candidate,
        evaluation=evaluation,
        max_triggers=cfg.max_triggers,
    )
    supp_ev = _dedupe_strs(evidence, limit=cfg.max_supporting_facts)
    key_assump = _dedupe_strs(assumptions, limit=cfg.max_assumptions)
    prim_risks = _dedupe_strs(risks, limit=cfg.max_risk_factors)
    c_notes = _dedupe_strs(cost_notes, limit=32)
    ep_warns = _dedupe_strs(warnings, limit=32)
    sorted_origins = tuple(sorted(origins, key=lambda o: o.value))

    sel_summary = (
        f"{candidate_id} ({family.value}) -> {eff_rec_status.value} "
        f"[completeness={overall_comp.value}]: {rank_sec.summary}"
    )[:512]

    core_payload = {
        "candidate_id": candidate_id,
        "family": family.value,
        "as_of_utc": as_of,
        "market_context_id": ctx_id,
        "ctx": ctx_sha,
        "completeness": overall_comp.value,
        "rec_status": eff_rec_status.value,
        "elig": elig_sec.model_dump(mode="json"),
        "eval": eval_sec.model_dump(mode="json"),
        "port": port_sec.model_dump(mode="json"),
        "rank": rank_sec.model_dump(mode="json"),
        "triggers": [t.model_dump(mode="json") for t in triggers],
        "supporting_evidence": supp_ev,
        "key_assumptions": key_assump,
        "primary_risk_factors": prim_risks,
        "cost_and_liquidity_notes": c_notes,
        "epistemic_warnings": ep_warns,
        "data_origins": [o.value for o in sorted_origins],
        "is_synth": is_synth,
    }
    chk = compute_strategy_sha256(core_payload)
    eid = f"expl_{candidate_id}_{chk[:12]}"[:256]

    return StrategyCandidateExplanation(
        explanation_id=eid,
        candidate_id=candidate_id,
        family=family,
        as_of_utc=as_of,
        market_context_id=ctx_id,
        market_context_checksum_sha256=ctx_sha,
        completeness_status=overall_comp,
        recommendation_status=eff_rec_status,
        eligibility_section=elig_sec,
        evaluation_section=eval_sec,
        portfolio_section=port_sec,
        ranking_section=rank_sec,
        selection_summary=sel_summary,
        supporting_evidence=supp_ev,
        key_assumptions=key_assump,
        primary_risk_factors=prim_risks,
        cost_and_liquidity_notes=c_notes,
        invalidation_triggers=triggers,
        epistemic_warnings=ep_warns,
        data_origins=sorted_origins,
        is_synthetic=is_synth,
        is_empirically_calibrated=rank_sec.is_empirically_calibrated,
        is_provisional=rank_sec.is_provisional,
        explanation_checksum_sha256=chk,
    )


def explain_strategy_entry(
    entry: RankedStrategyEntry,
    *,
    context: MarketContextSnapshot | None = None,
    all_entries: Sequence[RankedStrategyEntry] = (),
    config: StrategyExplanationConfig | None = None,
) -> StrategyCandidateExplanation:
    """Explain an eligible ranked/selected/alternative `RankedStrategyEntry`."""
    if not isinstance(entry, RankedStrategyEntry):
        raise StrategyValidationError("entry must be a RankedStrategyEntry instance.")
    return explain_candidate_decision(
        candidate_id=entry.candidate.candidate_id,
        family=entry.candidate.family,
        context=context,
        candidate=entry.candidate,
        evaluation=entry.evaluation,
        portfolio_impact=entry.portfolio_impact,
        eligibility=entry.eligibility,
        score=entry.score,
        recommendation_status=entry.recommendation_status,
        overall_eligible_rank=entry.overall_eligible_rank,
        selection_rank=entry.selection_rank,
        all_entries=all_entries,
        target_entry=entry,
        config=config,
    )


def explain_strategy_rejection(
    rejection: StrategyRejectionRecord,
    *,
    as_of_utc: datetime | None = None,
    context: MarketContextSnapshot | None = None,
    candidate: StrategyCandidateSpec | None = None,
    evaluation: StrategyEvaluationMetrics | None = None,
    portfolio_impact: PortfolioImpactAssessment | None = None,
    eligibility_decision: CandidateEligibilityDecision | None = None,
    fallback_is_synthetic: bool = False,
    fallback_data_origins: Sequence[EpistemicOriginTag] = (),
    operating_mode: OperatingMode | None = None,
) -> StrategyRejectionExplanation:
    """Explain why a candidate strategy was rejected without inventing missing facts."""
    if not isinstance(rejection, StrategyRejectionRecord):
        raise StrategyValidationError("rejection must be a StrategyRejectionRecord instance.")

    for art_name, art in (
        ("candidate", candidate),
        ("evaluation", evaluation),
        ("portfolio_impact", portfolio_impact),
        ("eligibility_decision", eligibility_decision),
    ):
        if art is None:
            continue
        if art.candidate_id != rejection.candidate_id:
            raise StrategyValidationError(
                f"{art_name}.candidate_id '{art.candidate_id}' mismatches "
                f"'{rejection.candidate_id}'."
            )
        if rejection.family is not None and art.family != rejection.family:
            raise StrategyValidationError(
                f"{art_name}.family '{art.family.value}' mismatches '{rejection.family.value}'."
            )

    codes: list[RejectionReasonCode] = [rejection.reason_code]
    if eligibility_decision is not None:
        for c in (
            *eligibility_decision.eligibility_reasons,
            *eligibility_decision.portfolio_reasons,
        ):
            if c not in codes:
                codes.append(c)

    root_cause = _classify_root_cause(codes)
    missing: list[str] = []
    if evaluation is None:
        missing.append("evaluation_metrics_absent")
    if portfolio_impact is None or not portfolio_impact.portfolio_assessed:
        missing.append("portfolio_assessment_absent")

    hints: list[str] = []
    for c in codes:
        hint = _REMEDIATION_HINTS.get(c)
        if hint is not None:
            hints.append(hint)

    origins: set[EpistemicOriginTag] = set(fallback_data_origins)
    is_synth = fallback_is_synthetic
    ts = None
    if context is not None:
        origins.update(context.provenance.data_origins)
        is_synth = is_synth or context.provenance.is_synthetic
        ts = context.as_of_utc
    if candidate is not None:
        origins.update(candidate.data_origins)
        is_synth = is_synth or candidate.is_synthetic
    if evaluation is not None:
        origins.update(evaluation.data_origins)
        is_synth = is_synth or evaluation.is_synthetic
        if ts is None:
            ts = evaluation.as_of_utc
    if portfolio_impact is not None:
        origins.update(portfolio_impact.data_origins)
        is_synth = is_synth or portfolio_impact.is_synthetic
        if ts is None:
            ts = portfolio_impact.as_of_utc
    if ts is None and as_of_utc is not None:
        ts = as_of_utc
    if ts is None:
        raise StrategyContextError(
            "explain_strategy_rejection requires as_of_utc or a context/evaluation/portfolio "
            "timestamp."
        )
    if not origins:
        origins.add(
            EpistemicOriginTag.SYNTHETIC_TEST
            if (
                is_synth
                or (
                    context is not None
                    and context.operating_mode == OperatingMode.SYNTHETIC_RESEARCH
                )
            )
            else EpistemicOriginTag.DERIVED_ANALYTICS
        )
    if is_synth:
        origins.add(EpistemicOriginTag.SYNTHETIC_TEST)
    eff_mode = (
        operating_mode
        if operating_mode is not None
        else (context.operating_mode if context is not None else None)
    )
    if eff_mode == OperatingMode.LIVE_ANALYTICAL and is_synth:
        raise StrategyDataProvenanceError(
            "LIVE_ANALYTICAL rejection explanation forbids synthetic artifacts."
        )

    comp_status = (
        ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
        if rejection.reason_code == RejectionReasonCode.MISSING_REQUIRED_RISK_DATA
        else ExplanationCompletenessStatus.COMPLETE
    )
    fam_lbl = rejection.family.value if rejection.family is not None else "CONTEXT_OR_UNSPECIFIED"
    summary = (
        f"Candidate '{rejection.candidate_id}' ({fam_lbl}) rejected at "
        f"{root_cause.value} via {rejection.reason_code.value}: {rejection.detail}"
    )[:512]
    sorted_origins = tuple(sorted(origins, key=lambda o: o.value))

    payload = {
        "candidate_id": rejection.candidate_id,
        "family": fam_lbl,
        "as_of_utc": ts,
        "completeness_status": comp_status.value,
        "decision_root_cause": root_cause.value,
        "codes": [c.value for c in codes],
        "obs": rejection.observed_value,
        "thr": rejection.threshold_value,
        "missing": missing,
        "hints": hints,
        "data_origins": [o.value for o in sorted_origins],
        "detail": rejection.detail,
        "is_synth": is_synth,
    }
    chk = compute_strategy_sha256(payload)
    return StrategyRejectionExplanation(
        rejection_id=f"rej_{rejection.candidate_id}_{chk[:12]}"[:256],
        candidate_id=rejection.candidate_id,
        family=rejection.family,
        as_of_utc=ts,
        completeness_status=comp_status,
        decision_root_cause=root_cause,
        triggered_codes=tuple(codes),
        observed_value=rejection.observed_value,
        threshold_value=rejection.threshold_value,
        missing_or_unavailable_inputs=tuple(missing),
        summary=summary,
        remediation_requirements=tuple(hints),
        data_origins=sorted_origins,
        is_synthetic=is_synth,
        explanation_checksum_sha256=chk,
    )


def explain_ranking_and_selection(
    ranking_result: StrategyRankingAndSelectionResult,
    *,
    context: MarketContextSnapshot | None = None,
    config: StrategyExplanationConfig | None = None,
) -> StrategyExplanationReport:
    """Produce a complete, deterministic explanation report from Stage 12.6 ranking output."""
    if not isinstance(ranking_result, StrategyRankingAndSelectionResult):
        raise StrategyValidationError(
            "ranking_result must be a StrategyRankingAndSelectionResult instance."
        )
    cfg = StrategyExplanationConfig() if config is None else config
    if not isinstance(cfg, StrategyExplanationConfig):
        raise StrategyValidationError("config must be a StrategyExplanationConfig instance.")

    if context is not None:
        if not isinstance(context, MarketContextSnapshot):
            raise StrategyValidationError("context must be MarketContextSnapshot.")
        if (
            context.context_id != ranking_result.market_context_id
            or context.context_checksum_sha256 != ranking_result.market_context_checksum_sha256
        ):
            raise StrategyContextError(
                "MarketContextSnapshot mismatches ranking_result context or checksum."
            )

    if (
        ranking_result.operating_mode == OperatingMode.LIVE_ANALYTICAL
        and ranking_result.is_synthetic
    ):
        raise StrategyDataProvenanceError(
            "LIVE_ANALYTICAL explanation cannot accept synthetic ranking results."
        )

    all_entries = ranking_result.ranked_entries
    dec_by_id = {d.candidate_id: d for d in ranking_result.eligibility_decisions}

    sel_expls = tuple(
        explain_strategy_entry(entry, context=context, all_entries=all_entries, config=cfg)
        for entry in ranking_result.selected
    )
    alt_expls = (
        tuple(
            explain_strategy_entry(entry, context=context, all_entries=all_entries, config=cfg)
            for entry in ranking_result.alternatives
        )
        if cfg.include_alternative_entries
        else ()
    )

    rejs_to_explain: list[StrategyRejectionRecord] = list(ranking_result.rejections)
    if cfg.include_prior_rejections:
        rejs_to_explain.extend(ranking_result.prior_rejections)

    rej_expls = tuple(
        explain_strategy_rejection(
            rej,
            as_of_utc=ranking_result.as_of_utc,
            context=context,
            eligibility_decision=dec_by_id.get(rej.candidate_id),
            fallback_is_synthetic=ranking_result.is_synthetic,
            fallback_data_origins=ranking_result.data_origins,
            operating_mode=ranking_result.operating_mode,
        )
        for rej in rejs_to_explain
    )

    origins: set[EpistemicOriginTag] = set(ranking_result.data_origins)
    is_synth = ranking_result.is_synthetic
    for ex in (*sel_expls, *alt_expls):
        origins.update(ex.data_origins)
        is_synth = is_synth or ex.is_synthetic
    for rx in rej_expls:
        origins.update(rx.data_origins)
        is_synth = is_synth or rx.is_synthetic
    if is_synth:
        origins.add(EpistemicOriginTag.SYNTHETIC_TEST)

    if (not sel_expls and not alt_expls and not rej_expls) or any(
        e.completeness_status != ExplanationCompletenessStatus.COMPLETE for e in sel_expls
    ):
        overall_comp = ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
    else:
        overall_comp = ExplanationCompletenessStatus.COMPLETE

    sys_limits: list[str] = [
        ranking_result.calibration_disclosure,
        "Physical expectation (P) and risk-neutral pricing (Q) remain strictly separated.",
        "Explanations document analytical outputs only; never imply guaranteed profitability.",
    ]
    sys_limits.extend(ranking_result.assumptions_notes)

    warnings: list[str] = list(ranking_result.warnings)
    if ranking_result.is_provisional:
        warnings.append(
            f"PROVISIONAL_RANKING: weight_status="
            f"{ranking_result.effective_weight_spec.calibration_status.value} ("
            f"{WeightCalibrationStatus.__name__})."
        )
    if is_synth:
        warnings.append("SYNTHETIC_FIXTURE_ONLY: Explanations reflect synthetic inputs.")

    sorted_report_origins = tuple(sorted(origins, key=lambda o: o.value))
    deduped_limits = _dedupe_strs(sys_limits, limit=64)
    deduped_warnings = _dedupe_strs(warnings, limit=64)
    payload = {
        "ranking_id": ranking_result.ranking_id,
        "ranking_chk": ranking_result.result_checksum_sha256,
        "as_of_utc": ranking_result.as_of_utc,
        "operating_mode": ranking_result.operating_mode.value,
        "market_context_id": ranking_result.market_context_id,
        "market_context_checksum_sha256": ranking_result.market_context_checksum_sha256,
        "calibration_availability": ranking_result.calibration_availability.value,
        "calibration_disclosure": ranking_result.calibration_disclosure,
        "is_calibrated": ranking_result.is_empirically_calibrated,
        "is_provisional": ranking_result.is_provisional,
        "is_synth": is_synth,
        "data_origins": [o.value for o in sorted_report_origins],
        "sel": [s.explanation_checksum_sha256 for s in sel_expls],
        "alt": [a.explanation_checksum_sha256 for a in alt_expls],
        "rej": [r.explanation_checksum_sha256 for r in rej_expls],
        "overall": overall_comp.value,
        "system_assumptions_and_limitations": list(deduped_limits),
        "epistemic_warnings": list(deduped_warnings),
    }
    rep_chk = compute_strategy_sha256(payload)
    rep_id = f"expl_report_{rep_chk[:16]}"

    return StrategyExplanationReport(
        report_id=rep_id,
        ranking_id=ranking_result.ranking_id,
        ranking_checksum_sha256=ranking_result.result_checksum_sha256,
        as_of_utc=ranking_result.as_of_utc,
        operating_mode=ranking_result.operating_mode,
        market_context_id=ranking_result.market_context_id,
        market_context_checksum_sha256=ranking_result.market_context_checksum_sha256,
        overall_completeness=overall_comp,
        calibration_availability=ranking_result.calibration_availability,
        is_empirically_calibrated=ranking_result.is_empirically_calibrated,
        is_provisional=ranking_result.is_provisional,
        calibration_disclosure=ranking_result.calibration_disclosure,
        selected_explanations=sel_expls,
        alternative_explanations=alt_expls,
        rejection_explanations=rej_expls,
        system_assumptions_and_limitations=deduped_limits,
        epistemic_warnings=deduped_warnings,
        data_origins=sorted_report_origins,
        is_synthetic=is_synth,
        report_checksum_sha256=rep_chk,
    )

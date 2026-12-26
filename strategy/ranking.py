"""Stage 12.6 Deterministic Multi-Objective Pareto Ranking and Selection Engine."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    FloatOperation,
    InvalidOperation,
    Overflow,
    localcontext,
)

from backtesting.validation.enums import FoldPartitionRole, ValidationWarningCode
from core.exceptions import DomainValidationError
from core.validators import coerce_strict_decimal
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from strategy.enums import (
    CalibrationAvailabilityStatus,
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    LiquidityAssessmentStatus,
    MarginAssessmentStatus,
    ObjectiveOptimizationDirection,
    OperatingMode,
    PayoffRiskProfile,
    PhysicalDistributionSource,
    PortfolioCompatibilityStatus,
    RecommendationStatus,
    RejectionReasonCode,
    WeightCalibrationStatus,
)
from strategy.exceptions import (
    StrategyDataProvenanceError,
    StrategyRankingError,
    StrategyResourceLimitError,
    StrategyValidationError,
)
from strategy.models import (
    CalibrationEvidenceSpec,
    CandidateEligibilityDecision,
    CandidateGenerationResult,
    MarketContextSnapshot,
    ObjectiveValueRecord,
    ParetoObjectiveVector,
    PortfolioImpactAssessment,
    PortfolioImpactBatchResult,
    RankedStrategyEntry,
    RankingWeightSpec,
    StrategyCandidateSpec,
    StrategyEvaluationBatchResult,
    StrategyEvaluationMetrics,
    StrategyRankingAndSelectionResult,
    StrategyRankingConfig,
    StrategyRejectionRecord,
    StrategyScoreBreakdown,
    compute_strategy_sha256,
)

__all__ = [
    "assign_pareto_frontiers",
    "compute_pareto_dominance",
    "rank_and_select_strategies",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_NEG_ONE = Decimal("-1")
_TWO = Decimal("2")
_FIVE = Decimal("5")
_NEG_TWO = Decimal("-2")
_EQUITY_DENOM_FLOOR_FACTOR = Decimal("0.01")
_WEIGHT_KEYS: tuple[str, ...] = (
    "w_net_roc",
    "w_tail_es",
    "w_model_uncertainty",
    "w_liquidity_drag",
    "w_portfolio_es",
)
_Q28_QUANT = Decimal("1e-28")
_BLOCKED_LIQUIDITY: frozenset[LiquidityAssessmentStatus] = frozenset(
    {
        LiquidityAssessmentStatus.FAIL_INSUFFICIENT_LIQUIDITY,
        LiquidityAssessmentStatus.FAIL_EOD_NOT_L1,
        LiquidityAssessmentStatus.FAIL_NO_QUOTE,
    }
)
_BLOCKED_PORTFOLIO_STATUSES: frozenset[PortfolioCompatibilityStatus] = frozenset(
    {
        PortfolioCompatibilityStatus.BLOCKED_VAR_ES_LIMIT,
        PortfolioCompatibilityStatus.BLOCKED_CONCENTRATION_LIMIT,
        PortfolioCompatibilityStatus.BLOCKED_GREEK_LIMIT,
        PortfolioCompatibilityStatus.BLOCKED_STRESS_LOSS,
        PortfolioCompatibilityStatus.BLOCKED_CASH_SHORTFALL,
    }
)
_UNDEFINED_RISK_PROFILES: frozenset[PayoffRiskProfile] = frozenset(
    {
        PayoffRiskProfile.UNDEFINED_UPSIDE,
        PayoffRiskProfile.UNDEFINED_TWO_SIDED_TAIL_EXPOSED,
    }
)


@contextmanager
def _isolated_ranking_decimal_context() -> Iterator[None]:
    """Run ranking math at 50 digits with ROUND_HALF_EVEN and no ambient Inexact traps."""
    ctx = Context(
        prec=50,
        rounding=ROUND_HALF_EVEN,
        traps=[DivisionByZero, FloatOperation, InvalidOperation, Overflow],
    )
    with localcontext(ctx):
        yield


def _ranking_dec(value: Decimal, field_name: str) -> Decimal:
    try:
        return coerce_strict_decimal(value, field_name)
    except DomainValidationError as exc:
        raise StrategyRankingError(str(exc)) from exc


def _q28(value: Decimal) -> Decimal:
    """Round sub-quantum values conservatively to 28 decimal places without E-notation."""
    val = _ranking_dec(value, "ranking_decimal")
    if val == _ZERO:
        return _ZERO
    exp = val.as_tuple().exponent
    if isinstance(exp, int) and exp < -28:
        return val.quantize(_Q28_QUANT, rounding=ROUND_HALF_EVEN)
    return val


def _clip(value: Decimal, lower: Decimal, upper: Decimal) -> Decimal:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


def _extract_vector_coords(
    vec: ParetoObjectiveVector | Sequence[Decimal],
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    if isinstance(vec, ParetoObjectiveVector):
        return vec.maximizing_tuple()
    if isinstance(vec, (str, bytes)) or not isinstance(vec, Sequence) or len(vec) != 5:
        raise StrategyRankingError(
            "Pareto dominance expects ParetoObjectiveVector or 5-element Decimal sequence."
        )
    cleaned: list[Decimal] = []
    for idx, item in enumerate(vec):
        cleaned.append(_ranking_dec(item, f"objective[{idx}]"))
    return (cleaned[0], cleaned[1], cleaned[2], cleaned[3], cleaned[4])


def compute_pareto_dominance(
    vector_a: ParetoObjectiveVector | Sequence[Decimal],
    vector_b: ParetoObjectiveVector | Sequence[Decimal],
    *,
    tolerance: Decimal = _ZERO,
) -> bool:
    """Return True iff maximization vector A strictly Pareto-dominates vector B.

    With default `tolerance == 0`, A dominates B iff `a_i >= b_i` for all coordinates and
    `a_j > b_j` for at least one coordinate. Equal vectors never dominate each other.
    """
    tol = _ranking_dec(tolerance, "tolerance")
    if tol < _ZERO:
        raise StrategyRankingError("Pareto dominance tolerance cannot be negative.")
    a = _extract_vector_coords(vector_a)
    b = _extract_vector_coords(vector_b)
    with _isolated_ranking_decimal_context():
        weakly_better = all(a_i >= b_i - tol for a_i, b_i in zip(a, b, strict=True))
        if not weakly_better:
            return False
        return any(a_i > b_i + tol for a_i, b_i in zip(a, b, strict=True))


def assign_pareto_frontiers(
    vectors_by_id: Mapping[str, ParetoObjectiveVector | Sequence[Decimal]],
    *,
    tolerance: Decimal = _ZERO,
) -> tuple[tuple[str, ...], ...]:
    """Partition candidate IDs into input-order-independent Pareto frontiers (Front 1 first)."""
    if not isinstance(vectors_by_id, Mapping):
        raise StrategyRankingError("vectors_by_id must be a mapping from candidate_id to vector.")
    if not vectors_by_id:
        return ()

    tol = _ranking_dec(tolerance, "tolerance")
    if tol < _ZERO:
        raise StrategyRankingError("Pareto dominance tolerance cannot be negative.")

    coords_by_id: dict[str, tuple[Decimal, Decimal, Decimal, Decimal, Decimal]] = {}
    for cid in sorted(vectors_by_id.keys()):
        if not isinstance(cid, str) or not cid.strip():
            raise StrategyRankingError("All candidate identifiers must be non-blank strings.")
        coords_by_id[cid] = _extract_vector_coords(vectors_by_id[cid])

    sorted_cids = sorted(coords_by_id.keys())
    dominated_by: dict[str, set[str]] = {cid: set() for cid in sorted_cids}
    with _isolated_ranking_decimal_context():
        for cid_a in sorted_cids:
            va = coords_by_id[cid_a]
            for cid_b in sorted_cids:
                if cid_a == cid_b:
                    continue
                vb = coords_by_id[cid_b]
                if compute_pareto_dominance(va, vb, tolerance=tol):
                    dominated_by[cid_b].add(cid_a)

    remaining: set[str] = set(sorted_cids)
    frontiers: list[tuple[str, ...]] = []
    while remaining:
        front = tuple(
            cid for cid in sorted_cids if cid in remaining and not (dominated_by[cid] & remaining)
        )
        if not front:
            # Guard against degenerate tolerance loops if tol > 0 broke strict acyclicity.
            raise StrategyRankingError(
                "Pareto frontier construction encountered non-acyclic dominance cycle."
            )
        frontiers.append(front)
        remaining.difference_update(front)
    return tuple(frontiers)


def _equal_weight_fallback_spec(
    reason_id: str = "fallback_equal_weight_unoptimized",
) -> RankingWeightSpec:
    eq = Decimal("0.20")
    return RankingWeightSpec(
        weight_calibration_id=reason_id,
        calibration_status=WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED,
        w_net_roc=eq,
        w_tail_es=eq,
        w_model_uncertainty=eq,
        w_liquidity_drag=eq,
        w_portfolio_es=eq,
    )


def _validate_calibration_evidence(
    *,
    weight_spec: RankingWeightSpec,
    evidence: CalibrationEvidenceSpec,
    context_as_of_utc: object,
) -> tuple[bool, str]:
    """Validate whether supplied calibration evidence proves causal empirical calibration."""
    from datetime import datetime

    assert isinstance(context_as_of_utc, datetime)
    if evidence.is_synthetic_data:
        return False, "Calibration evidence is tagged is_synthetic_data=True."
    if EpistemicOriginTag.SYNTHETIC_TEST in evidence.observed_data_origins:
        return False, "Calibration evidence contains SYNTHETIC_TEST origin."
    if evidence.empirical_status != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED:
        return (
            False,
            f"Calibration empirical_status is '{evidence.empirical_status.value}', "
            "not HISTORICAL_MARKET_DATA_EVALUATED.",
        )
    if evidence.validation_verdict != ValidationVerdict.PASS:
        verdict_txt = evidence.validation_verdict.value if evidence.validation_verdict else "None"
        return False, f"Calibration validation_verdict is '{verdict_txt}', not PASS."
    if not any(
        orig in (EpistemicOriginTag.OBSERVED_L1, EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT)
        for orig in evidence.observed_data_origins
    ):
        return (
            False,
            "Calibration evidence requires at least one observed market data origin "
            "(OBSERVED_L1 or OBSERVED_EOD_SETTLEMENT).",
        )
    if evidence.eval_partition_role != FoldPartitionRole.VALIDATION:
        return (
            False,
            f"Calibration eval_partition_role '{evidence.eval_partition_role.value}' "
            "must be FoldPartitionRole.VALIDATION (in-sample/test/holdout disallowed).",
        )
    if evidence.as_of_utc > context_as_of_utc:
        return False, "Calibration evidence as_of_utc exceeds MarketContextSnapshot.as_of_utc."

    hist = evidence.selection_history
    if hist is None:
        return False, "Calibration evidence lacks ParameterSelectionHistory."
    if hist.total_candidates_tested > 25:
        return (
            False,
            f"Calibration tested {hist.total_candidates_tested} candidates exceeding cap 25.",
        )
    if not hist.validation_window_eval_counts:
        return False, "Calibration ParameterSelectionHistory lacks validation_window_eval_counts."
    if ValidationWarningCode.VALIDATION_WINDOW_REUSED in hist.warnings:
        return False, "Calibration history flagged VALIDATION_WINDOW_REUSED."
    max_window_budget = min(25, hist.criterion.max_evaluations_per_validation_window)
    for wkey, wcnt in hist.validation_window_eval_counts.items():
        if wcnt > max_window_budget:
            return (
                False,
                f"Validation window '{wkey}' evaluation count ({wcnt}) exceeds cap "
                f"({max_window_budget}).",
            )
    if not hist.trials:
        return False, "Calibration ParameterSelectionHistory contains zero trials."
    distinct_trial_cids = {t.candidate_id for t in hist.trials}
    if len(distinct_trial_cids) > 25 or len(distinct_trial_cids) > hist.total_candidates_tested:
        return (
            False,
            f"Calibration trials contain {len(distinct_trial_cids)} distinct candidates "
            f"(declared={hist.total_candidates_tested}, cap=25).",
        )
    for trial in hist.trials:
        if trial.eval_partition_role not in (FoldPartitionRole.VALIDATION, FoldPartitionRole.TRAIN):
            return (
                False,
                f"Calibration trial {trial.trial_index} used protected partition "
                f"'{trial.eval_partition_role.value}'.",
            )
    if not any(
        trial.candidate_id == hist.winning_candidate_id
        and trial.accepted
        and trial.eval_partition_role == FoldPartitionRole.VALIDATION
        for trial in hist.trials
    ):
        return (
            False,
            (
                f"Calibration winning_candidate_id '{hist.winning_candidate_id}' "
                "has no accepted VALIDATION trial."
            ),
        )

    wref = evidence.calibrated_weights_reference
    if set(wref.keys()) != set(_WEIGHT_KEYS):
        return False, "Calibration calibrated_weights_reference does not cover all 5 weights."
    with _isolated_ranking_decimal_context():
        for k in _WEIGHT_KEYS:
            spec_val = getattr(weight_spec, k)
            ref_val = wref[k]
            if abs(spec_val - ref_val) > Decimal("1e-12"):
                return (
                    False,
                    f"Weight '{k}' ({spec_val}) mismatches calibrated reference ({ref_val}).",
                )
    return True, "Validated causal empirical walk-forward calibration evidence."


def _resolve_calibration_and_weights(
    *,
    config: StrategyRankingConfig,
    context: MarketContextSnapshot,
) -> tuple[
    RankingWeightSpec,
    CalibrationAvailabilityStatus,
    bool,
    bool,
    str,
    list[str],
]:
    """Resolve effective ranking weights & honest empirical calibration status."""
    warns: list[str] = []
    ws = config.weight_spec

    if ws.calibration_status == WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED:
        if config.calibration_evidence is not None:
            warns.append(
                "CalibrationEvidenceSpec was supplied alongside EQUAL_WEIGHT_UNOPTIMIZED; "
                "weights remain uncalibrated equal weights."
            )
        return (
            ws,
            CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT,
            False,
            True,
            (
                "Ranking uses equal unoptimized weights (0.20 per objective); no empirical "
                "walk-forward weight calibration was applied (provisional ordering)."
            ),
            warns,
        )

    if ws.calibration_status == WeightCalibrationStatus.SINGLE_RATIO_SORT:
        return (
            ws,
            CalibrationAvailabilityStatus.UNAVAILABLE_SINGLE_RATIO_SORT,
            False,
            True,
            (
                "Ranking uses a single-ratio priority sort (1.0 on one objective); weights are not "
                "empirically calibrated (provisional ordering)."
            ),
            warns,
        )

    # WeightCalibrationStatus.WALK_FORWARD_CALIBRATED requested
    if config.calibration_evidence is None:
        msg = (
            "WALK_FORWARD_CALIBRATED weights requested without CalibrationEvidenceSpec; "
            "empirical calibration data unavailable."
        )
        if (
            context.operating_mode == OperatingMode.LIVE_ANALYTICAL
            or not config.allow_provisional_fallback_when_calibration_unavailable
        ):
            raise StrategyDataProvenanceError(msg)
        warns.append(f"{msg} Downgraded to provisional EQUAL_WEIGHT_UNOPTIMIZED (0.20 each).")
        return (
            _equal_weight_fallback_spec(),
            CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT,
            False,
            True,
            (
                "Empirical calibration artifact missing; downgraded from requested "
                "WALK_FORWARD_CALIBRATED weights to unoptimized equal weights (0.20 each, "
                "provisional ordering only; implies no predictive superiority or profitability)."
            ),
            warns,
        )

    ok, detail = _validate_calibration_evidence(
        weight_spec=ws,
        evidence=config.calibration_evidence,
        context_as_of_utc=context.as_of_utc,
    )
    if not ok:
        if (
            config.fail_on_invalid_calibration_evidence
            or context.operating_mode == OperatingMode.LIVE_ANALYTICAL
            or not config.allow_provisional_fallback_when_calibration_unavailable
        ):
            raise StrategyDataProvenanceError(f"Invalid calibration artifact rejected: {detail}")
        warns.append(
            f"Invalid calibration artifact ({detail}); downgraded to provisional "
            "EQUAL_WEIGHT_UNOPTIMIZED."
        )
        return (
            _equal_weight_fallback_spec("invalid_evidence_provisional_equal_weight"),
            CalibrationAvailabilityStatus.INVALID_OR_UNVERIFIED,
            False,
            True,
            (
                f"Calibration artifact invalid ({detail}); downgraded to unoptimized equal weights "
                "(provisional ordering only)."
            ),
            warns,
        )

    if context.provenance.is_synthetic:
        msg = (
            "Empirically calibrated weights cannot certify a synthetic market context as "
            "empirically validated live intelligence."
        )
        if context.operating_mode == OperatingMode.LIVE_ANALYTICAL:
            raise StrategyDataProvenanceError(msg)
        warns.append(msg)

    sel_id = (
        config.calibration_evidence.selection_history.selection_id
        if config.calibration_evidence.selection_history
        else ""
    )
    return (
        ws,
        CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED,
        True,
        False,
        (
            f"Empirically calibrated walk-forward weights verified via evidence "
            f"'{config.calibration_evidence.evidence_id}' (selection_id='{sel_id}')."
        ),
        warns,
    )


def _unpack_candidates_and_rejections(
    *,
    candidates: CandidateGenerationResult | Sequence[StrategyCandidateSpec],
    evaluations: StrategyEvaluationBatchResult | Sequence[StrategyEvaluationMetrics],
    portfolio_assessments: PortfolioImpactBatchResult | Sequence[PortfolioImpactAssessment] | None,
    prior_rejections: Sequence[StrategyRejectionRecord],
    context: MarketContextSnapshot,
    config: StrategyRankingConfig,
) -> tuple[
    tuple[StrategyCandidateSpec, ...],
    dict[str, StrategyEvaluationMetrics],
    dict[str, PortfolioImpactAssessment] | None,
    tuple[StrategyRejectionRecord, ...],
]:
    accum_prior: list[StrategyRejectionRecord] = []
    if isinstance(candidates, CandidateGenerationResult):
        if (
            candidates.market_context_id != context.context_id
            or candidates.market_context_checksum_sha256 != context.context_checksum_sha256
            or candidates.as_of_utc != context.as_of_utc
            or candidates.operating_mode != context.operating_mode
        ):
            raise StrategyDataProvenanceError(
                "CandidateGenerationResult mismatches MarketContextSnapshot identity/mode/as_of."
            )
        cand_seq: Sequence[StrategyCandidateSpec] = candidates.candidates
        accum_prior.extend(candidates.rejections)
    elif isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
        cand_seq = candidates
    else:
        raise StrategyValidationError(
            "candidates must be a CandidateGenerationResult or Sequence[StrategyCandidateSpec]."
        )

    if len(cand_seq) > config.max_candidates:
        raise StrategyResourceLimitError(
            f"Candidate count ({len(cand_seq)}) exceeds max_candidates ({config.max_candidates})."
        )

    cand_map: dict[str, StrategyCandidateSpec] = {}
    for idx, c in enumerate(cand_seq):
        if not isinstance(c, StrategyCandidateSpec):
            raise StrategyValidationError(
                f"candidates[{idx}] must be a StrategyCandidateSpec instance."
            )
        if c.candidate_id in cand_map:
            raise StrategyRankingError(
                f"Duplicate candidate_id '{c.candidate_id}' in candidates input."
            )
        cand_map[c.candidate_id] = c

    if isinstance(evaluations, StrategyEvaluationBatchResult):
        if (
            evaluations.market_context_id != context.context_id
            or evaluations.market_context_checksum_sha256 != context.context_checksum_sha256
            or evaluations.as_of_utc != context.as_of_utc
            or evaluations.operating_mode != context.operating_mode
        ):
            raise StrategyDataProvenanceError(
                "StrategyEvaluationBatchResult mismatches MarketContextSnapshot "
                "identity/mode/as_of."
            )
        eval_seq: Sequence[StrategyEvaluationMetrics] = evaluations.evaluated
        accum_prior.extend(evaluations.rejections)
    elif isinstance(evaluations, Sequence) and not isinstance(evaluations, (str, bytes)):
        eval_seq = evaluations
    else:
        raise StrategyValidationError(
            "evaluations must be a StrategyEvaluationBatchResult or "
            "Sequence[StrategyEvaluationMetrics]."
        )

    eval_map: dict[str, StrategyEvaluationMetrics] = {}
    for idx, ev in enumerate(eval_seq):
        if not isinstance(ev, StrategyEvaluationMetrics):
            raise StrategyValidationError(
                f"evaluations[{idx}] must be a StrategyEvaluationMetrics instance."
            )
        if ev.candidate_id in eval_map:
            raise StrategyRankingError(
                f"Duplicate evaluation entry for candidate_id '{ev.candidate_id}'."
            )
        if ev.candidate_id not in cand_map:
            raise StrategyRankingError(
                f"Evaluation references unknown candidate_id '{ev.candidate_id}' not in candidates."
            )
        eval_map[ev.candidate_id] = ev

    port_map: dict[str, PortfolioImpactAssessment] | None = None
    if portfolio_assessments is not None:
        if isinstance(portfolio_assessments, PortfolioImpactBatchResult):
            if (
                portfolio_assessments.market_context_id != context.context_id
                or portfolio_assessments.market_context_checksum_sha256
                != context.context_checksum_sha256
                or portfolio_assessments.as_of_utc != context.as_of_utc
            ):
                raise StrategyDataProvenanceError(
                    "PortfolioImpactBatchResult mismatches MarketContextSnapshot identity/as_of."
                )
            port_seq: Sequence[PortfolioImpactAssessment] = portfolio_assessments.assessments
        elif isinstance(portfolio_assessments, Sequence) and not isinstance(
            portfolio_assessments, (str, bytes)
        ):
            port_seq = portfolio_assessments
        else:
            raise StrategyValidationError(
                "portfolio_assessments must be a PortfolioImpactBatchResult or "
                "Sequence[PortfolioImpactAssessment]."
            )

        port_map = {}
        for idx, p in enumerate(port_seq):
            if not isinstance(p, PortfolioImpactAssessment):
                raise StrategyValidationError(
                    f"portfolio_assessments[{idx}] must be PortfolioImpactAssessment."
                )
            if p.candidate_id in port_map:
                raise StrategyRankingError(
                    f"Duplicate portfolio assessment for candidate_id '{p.candidate_id}'."
                )
            if p.candidate_id not in cand_map:
                raise StrategyRankingError(
                    f"Portfolio assessment references unknown candidate_id '{p.candidate_id}'."
                )
            port_map[p.candidate_id] = p

    if isinstance(prior_rejections, (str, bytes)) or not isinstance(prior_rejections, Sequence):
        raise StrategyValidationError("prior_rejections must be a sequence.")
    for idx, pr in enumerate(prior_rejections):
        if not isinstance(pr, StrategyRejectionRecord):
            raise StrategyValidationError(
                f"prior_rejections[{idx}] must be StrategyRejectionRecord."
            )
        accum_prior.append(pr)

    seen_prior: set[tuple[str, str, str]] = set()
    clean_prior: list[StrategyRejectionRecord] = []
    for pr in sorted(
        accum_prior,
        key=lambda r: (
            r.candidate_id,
            r.reason_code.value,
            r.family.value if r.family is not None else "",
            r.detail,
        ),
    ):
        sig = (pr.candidate_id, pr.reason_code.value, pr.detail)
        if sig not in seen_prior:
            seen_prior.add(sig)
            clean_prior.append(pr)

    ordered_cands = tuple(cand_map[cid] for cid in sorted(cand_map.keys()))
    return ordered_cands, eval_map, port_map, tuple(clean_prior)


def _evaluate_candidate_eligibility(
    *,
    cand: StrategyCandidateSpec,
    ev: StrategyEvaluationMetrics | None,
    port: PortfolioImpactAssessment | None,
    portfolio_supplied: bool,
    context: MarketContextSnapshot,
    config: StrategyRankingConfig,
) -> tuple[CandidateEligibilityDecision, StrategyRejectionRecord | None]:
    elig_reasons: list[RejectionReasonCode] = []
    port_reasons: list[RejectionReasonCode] = []
    notes: list[str] = []

    if not context.eligibility.is_eligible_for_recommendation_generation:
        elig_reasons.extend(
            context.eligibility.rejection_reasons or (RejectionReasonCode.INVALID_MARKET_CONTEXT,)
        )
        notes.append("MarketContextSnapshot marked ineligible for recommendations.")

    if context.operating_mode == OperatingMode.LIVE_ANALYTICAL:
        if not context.eligibility.is_eligible_for_live_mode:
            elig_reasons.append(RejectionReasonCode.INCOMPATIBLE_OPERATING_MODE)
            notes.append("MarketContextSnapshot not eligible for LIVE_ANALYTICAL mode.")
        if cand.is_synthetic or EpistemicOriginTag.SYNTHETIC_TEST in cand.data_origins:
            elig_reasons.append(RejectionReasonCode.SYNTHETIC_DATA_BLOCKED)
            notes.append("Candidate carries synthetic origin in LIVE_ANALYTICAL mode.")

    if cand.liquidity_status in _BLOCKED_LIQUIDITY:
        elig_reasons.append(RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY)
        notes.append(f"Liquidity gate failed: {cand.liquidity_status.value}.")

    if cand.margin_status != MarginAssessmentStatus.WITHIN_CAPITAL_BUDGET:
        elig_reasons.append(RejectionReasonCode.EXCEEDS_CAPITAL_OR_MARGIN)
        notes.append(f"Margin gate failed: {cand.margin_status.value}.")

    if not config.allow_undefined_risk and cand.risk_profile in _UNDEFINED_RISK_PROFILES:
        elig_reasons.append(RejectionReasonCode.UNDEFINED_RISK_BLOCKED)
        notes.append(f"Undefined risk profile '{cand.risk_profile.value}' disabled.")

    if cand.strategy.underlying_asset_id != context.underlying_asset.asset_id:
        elig_reasons.append(RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY)
        notes.append(
            f"Candidate underlying '{cand.strategy.underlying_asset_id}' mismatches "
            f"context '{context.underlying_asset.asset_id}'."
        )

    roc_failed = False
    pop_failed = False
    if ev is None:
        elig_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
        notes.append("Missing Stage 12.4 StrategyEvaluationMetrics.")
    else:
        if (
            ev.as_of_utc != context.as_of_utc
            or ev.market_context_id != context.context_id
            or ev.market_context_checksum_sha256 != context.context_checksum_sha256
        ):
            elig_reasons.append(RejectionReasonCode.INVALID_MARKET_CONTEXT)
            notes.append("Evaluation metadata mismatches MarketContextSnapshot.")
        if ev.family != cand.family or ev.currency != cand.strategy.currency:
            elig_reasons.append(RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY)
            notes.append("Evaluation family/currency mismatches StrategyCandidateSpec.")
        if ev.evaluation_horizon_days > cand.evaluation_horizon_days:
            elig_reasons.append(RejectionReasonCode.INVALID_EXPIRY_HORIZON)
            notes.append(
                f"Evaluation horizon ({ev.evaluation_horizon_days}d) exceeds candidate horizon "
                f"({cand.evaluation_horizon_days}d)."
            )
        if context.operating_mode == OperatingMode.LIVE_ANALYTICAL:
            if ev.is_synthetic or EpistemicOriginTag.SYNTHETIC_TEST in ev.data_origins:
                elig_reasons.append(RejectionReasonCode.SYNTHETIC_DATA_BLOCKED)
                notes.append("Evaluation carries synthetic provenance in LIVE_ANALYTICAL mode.")
            if ev.physical_source in (
                PhysicalDistributionSource.THEORETICAL_PROXY_GBM,
                PhysicalDistributionSource.DEGRADED_UNAVAILABLE,
            ):
                elig_reasons.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                notes.append(
                    f"Evaluation source '{ev.physical_source.value}' disallowed in "
                    "LIVE_ANALYTICAL mode."
                )
        if (
            config.max_evaluation_horizon_days is not None
            and ev.evaluation_horizon_days > config.max_evaluation_horizon_days
        ):
            elig_reasons.append(RejectionReasonCode.INVALID_EXPIRY_HORIZON)
            notes.append(
                f"evaluation_horizon_days={ev.evaluation_horizon_days} exceeds configured "
                f"max_evaluation_horizon_days={config.max_evaluation_horizon_days}."
            )
        if ev.evaluation_status in (EvaluationStatus.REJECTED, EvaluationStatus.FAILED):
            elig_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
            notes.append(f"Evaluation status is '{ev.evaluation_status.value}'.")
        if ev.physical_status in (
            EvaluationMetricStatus.UNAVAILABLE,
            EvaluationMetricStatus.UNSUPPORTED,
            EvaluationMetricStatus.FAILED,
        ):
            elig_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
            notes.append(f"Physical distribution status is '{ev.physical_status.value}'.")
        elif (
            ev.physical_status == EvaluationMetricStatus.DEGRADED_PROXY
            and not config.allow_degraded_proxy_evaluation
        ):
            elig_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
            notes.append("DEGRADED_PROXY physical evaluation disallowed by config.")

        missing_core = (
            ev.physical_expected_net_pnl is None
            or ev.physical_return_on_capital is None
            or ev.physical_probability_of_profit is None
            or ev.physical_es_95 is None
            or ev.forecast_uncertainty_pnl_band is None
            or ev.net_ev_under_15x_friction is None
            or ev.costs.expected_total_round_trip_cost is None
            or ev.capital_and_risk.capital_required <= _ZERO
        )
        if missing_core:
            elig_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
            notes.append(
                "Missing required Stage 12.4 physical/risk/cost measurements or capital <= 0."
            )
        else:
            assert ev.physical_return_on_capital is not None
            assert ev.net_ev_under_15x_friction is not None
            assert ev.physical_probability_of_profit is not None
            if ev.physical_return_on_capital < config.min_expected_roc:
                roc_failed = True
                elig_reasons.append(RejectionReasonCode.NEGATIVE_NET_EXPECTED_VALUE)
                notes.append(
                    f"physical_return_on_capital={ev.physical_return_on_capital} < "
                    f"min_expected_roc={config.min_expected_roc}."
                )
            if config.require_positive_15x_friction_ev and ev.net_ev_under_15x_friction <= _ZERO:
                elig_reasons.append(RejectionReasonCode.FAILS_COST_FRICTION_STRESS)
                notes.append(f"net_ev_under_15x_friction={ev.net_ev_under_15x_friction} <= 0.")
            if (
                config.min_pop_p is not None
                and ev.physical_probability_of_profit < config.min_pop_p
            ):
                pop_failed = True
                elig_reasons.append(RejectionReasonCode.NEGATIVE_NET_EXPECTED_VALUE)
                notes.append(
                    f"physical_probability_of_profit={ev.physical_probability_of_profit} < "
                    f"min_pop_p={config.min_pop_p}."
                )

    # Portfolio compatibility gate (strictly separated from hard standalone eligibility)
    if portfolio_supplied:
        if port is None:
            port_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
            notes.append("Missing Stage 12.5 PortfolioImpactAssessment.")
        else:
            if (
                port.as_of_utc != context.as_of_utc
                or port.market_context_id != context.context_id
                or port.market_context_checksum_sha256 != context.context_checksum_sha256
            ):
                port_reasons.append(RejectionReasonCode.INVALID_MARKET_CONTEXT)
                notes.append("PortfolioImpactAssessment mismatches MarketContextSnapshot.")
            if port.family != cand.family:
                port_reasons.append(RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY)
                notes.append("PortfolioImpactAssessment family mismatches candidate.")
            if (
                port.portfolio_assessed
                and port.capital_margin_impact is not None
                and (
                    port.capital_margin_impact.candidate_currency != cand.strategy.currency
                    or (
                        port.baseline_exposure is not None
                        and port.capital_margin_impact.base_currency
                        != port.baseline_exposure.base_currency
                    )
                )
            ):
                port_reasons.append(RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY)
                notes.append(
                    "PortfolioImpactAssessment currency mismatches candidate/baseline exposure."
                )
            if context.operating_mode == OperatingMode.LIVE_ANALYTICAL and (
                port.is_synthetic or EpistemicOriginTag.SYNTHETIC_TEST in port.data_origins
            ):
                port_reasons.append(RejectionReasonCode.SYNTHETIC_DATA_BLOCKED)
                notes.append("PortfolioImpactAssessment carries synthetic provenance in LIVE mode.")
            if config.require_portfolio_assessment and not port.portfolio_assessed:
                port_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
                notes.append("require_portfolio_assessment=True but portfolio_assessed=False.")
            if port.is_blocking or port.compatibility_status in _BLOCKED_PORTFOLIO_STATUSES:
                port_reasons.extend(
                    port.rejection_reasons or (RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH,)
                )
                notes.append(f"Blocked by Stage 12.5 overlay: {port.compatibility_status.value}.")
            if (
                port.portfolio_assessed
                and config.require_portfolio_es_when_assessed
                and (
                    port.primary_tail_risk_methodology is None
                    or port.primary_tail_risk_methodology not in port.tail_risk_by_method
                )
            ):
                port_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
                notes.append("Portfolio tail-risk ES required when portfolio is assessed.")
            if (
                port.portfolio_assessed
                and config.block_when_preexisting_portfolio_breach
                and port.has_preexisting_breaches
            ):
                port_reasons.append(RejectionReasonCode.PREEXISTING_PORTFOLIO_BREACH)
                notes.append("Blocked by pre-existing portfolio breach policy.")
    elif config.require_portfolio_assessment:
        port_reasons.append(RejectionReasonCode.MISSING_REQUIRED_RISK_DATA)
        notes.append("PortfolioImpactAssessment required by ranking_config but omitted.")

    hard_ok = len(elig_reasons) == 0
    port_ok = len(port_reasons) == 0
    overall_ok = hard_ok and port_ok

    dedup_elig = tuple(dict.fromkeys(elig_reasons))
    dedup_port = tuple(dict.fromkeys(port_reasons))
    decision = CandidateEligibilityDecision(
        candidate_id=cand.candidate_id,
        family=cand.family,
        hard_eligible=hard_ok,
        portfolio_compatible=port_ok,
        overall_eligible=overall_ok,
        eligibility_reasons=dedup_elig,
        portfolio_reasons=dedup_port,
        notes=tuple(notes),
    )

    if overall_ok:
        return decision, None

    primary_reason = dedup_elig[0] if dedup_elig else dedup_port[0]
    obs_val: str | None = None
    thresh_val: str | None = None
    if ev is not None and primary_reason == RejectionReasonCode.NEGATIVE_NET_EXPECTED_VALUE:
        if roc_failed:
            obs_val = str(ev.physical_return_on_capital)
            thresh_val = str(config.min_expected_roc)
        elif pop_failed:
            obs_val = str(ev.physical_probability_of_profit)
            thresh_val = str(config.min_pop_p)
    elif ev is not None and primary_reason == RejectionReasonCode.FAILS_COST_FRICTION_STRESS:
        obs_val = str(ev.net_ev_under_15x_friction)
        thresh_val = "> 0"

    rej = StrategyRejectionRecord(
        candidate_id=cand.candidate_id,
        family=cand.family,
        reason_code=primary_reason,
        detail=" ; ".join(notes)[:512] if notes else primary_reason.value,
        observed_value=obs_val,
        threshold_value=thresh_val,
    )
    return decision, rej


def _build_objective_vector(
    *,
    cand: StrategyCandidateSpec,
    ev: StrategyEvaluationMetrics,
    port: PortfolioImpactAssessment | None,
    weights: RankingWeightSpec,
    context: MarketContextSnapshot,
) -> ParetoObjectiveVector:
    """Compute candidate-independent 5-objective dimensionless vector z(c) per methodology."""
    assert ev.physical_return_on_capital is not None
    assert ev.physical_es_95 is not None
    assert ev.forecast_uncertainty_pnl_band is not None
    assert ev.costs.expected_total_round_trip_cost is not None

    cap_local = ev.capital_and_risk.capital_required
    if cap_local <= _ZERO:
        raise StrategyRankingError(
            f"Candidate '{cand.candidate_id}' has non-positive capital_required={cap_local}."
        )

    port_assessed = port is not None and port.portfolio_assessed
    has_port_es = (
        port_assessed
        and port is not None
        and port.primary_tail_risk_methodology is not None
        and port.primary_tail_risk_methodology in port.tail_risk_by_method
        and port.capital_margin_impact is not None
        and port.baseline_exposure is not None
    )

    domain_ccy = (
        port.baseline_exposure.base_currency
        if port_assessed and port is not None and port.baseline_exposure is not None
        else ev.currency
    )
    meth_tag = (
        port.primary_tail_risk_methodology.value
        if has_port_es and port is not None and port.primary_tail_risk_methodology is not None
        else "NONE"
    )
    domain_key = (
        f"ctx={context.context_checksum_sha256[:12]}"
        f"|ccy={domain_ccy}|port={port_assessed}|pes={has_port_es}|pm={meth_tag}"
    )

    with _isolated_ranking_decimal_context():
        raw_roc = ev.physical_return_on_capital
        norm_roc = _q28(_clip(raw_roc, _NEG_ONE, _TWO))

        raw_es_ratio = ev.physical_es_95 / cap_local
        norm_es = _q28(_clip(raw_es_ratio, _ZERO, _FIVE))

        raw_unc_ratio = ev.forecast_uncertainty_pnl_band / cap_local
        norm_unc = _q28(_clip(raw_unc_ratio, _ZERO, _FIVE))

        raw_liq_ratio = ev.costs.expected_total_round_trip_cost / cap_local
        norm_liq = _q28(_clip(raw_liq_ratio, _ZERO, _TWO))

        raw_port_es: Decimal | None = None
        if has_port_es and port is not None:
            assert port.primary_tail_risk_methodology is not None
            assert port.capital_margin_impact is not None
            assert port.baseline_exposure is not None
            tail_imp = port.tail_risk_by_method[port.primary_tail_risk_methodology]
            cap_base = cap_local * port.capital_margin_impact.fx_rate_to_base
            eq_floor = (
                max(_ZERO, port.baseline_exposure.portfolio_equity_base)
                * _EQUITY_DENOM_FLOOR_FACTOR
            )
            denom_base = max(cap_base, eq_floor)
            raw_port_es = tail_imp.incremental_es_base / denom_base
            norm_port = _q28(_clip(raw_port_es, _NEG_TWO, _FIVE))
            port_status = EvaluationMetricStatus.AVAILABLE
            port_note = (
                f"Delta ES ({port.primary_tail_risk_methodology.value}) scaled by "
                "max(capital_base, 1% baseline_equity_base)."
            )
        else:
            norm_port = _ZERO
            port_status = EvaluationMetricStatus.UNAVAILABLE
            port_note = (
                "No assessed portfolio tail ES available; uniformly neutral 0 across candidates."
            )

        records = (
            ObjectiveValueRecord(
                objective_name="net_roc_norm",
                direction=ObjectiveOptimizationDirection.MAXIMIZE,
                status=ev.physical_status,
                raw_value=_q28(raw_roc),
                normalized_value=norm_roc,
                pareto_coordinate=norm_roc,
                weight=weights.w_net_roc,
                unit="dimensionless_ratio",
                comparable=True,
                note="Physical net expected return on capital clipped to [-1, 2].",
            ),
            ObjectiveValueRecord(
                objective_name="tail_es_norm",
                direction=ObjectiveOptimizationDirection.MINIMIZE,
                status=ev.physical_status,
                raw_value=_q28(raw_es_ratio),
                normalized_value=norm_es,
                pareto_coordinate=norm_es.copy_negate(),
                weight=weights.w_tail_es,
                unit="dimensionless_ratio",
                comparable=True,
                note="Physical ES_95 / capital_required clipped to [0, 5].",
            ),
            ObjectiveValueRecord(
                objective_name="model_uncertainty_norm",
                direction=ObjectiveOptimizationDirection.MINIMIZE,
                status=ev.physical_status,
                raw_value=_q28(raw_unc_ratio),
                normalized_value=norm_unc,
                pareto_coordinate=norm_unc.copy_negate(),
                weight=weights.w_model_uncertainty,
                unit="dimensionless_ratio",
                comparable=True,
                note="Forecast uncertainty PnL band / capital_required clipped to [0, 5].",
            ),
            ObjectiveValueRecord(
                objective_name="liquidity_drag_norm",
                direction=ObjectiveOptimizationDirection.MINIMIZE,
                status=EvaluationMetricStatus.AVAILABLE,
                raw_value=_q28(raw_liq_ratio),
                normalized_value=norm_liq,
                pareto_coordinate=norm_liq.copy_negate(),
                weight=weights.w_liquidity_drag,
                unit="dimensionless_ratio",
                comparable=True,
                note=(
                    "Expected round-trip slippage and fee drag / capital_required "
                    "clipped to [0, 2]."
                ),
            ),
            ObjectiveValueRecord(
                objective_name="portfolio_es_norm",
                direction=ObjectiveOptimizationDirection.MINIMIZE,
                status=port_status,
                raw_value=_q28(raw_port_es) if raw_port_es is not None else None,
                normalized_value=norm_port if has_port_es else None,
                pareto_coordinate=norm_port.copy_negate() if has_port_es else None,
                weight=weights.w_portfolio_es,
                unit="dimensionless_ratio",
                comparable=True,
                note=port_note,
            ),
        )

    return ParetoObjectiveVector(
        net_roc_norm=norm_roc,
        tail_es_norm=norm_es,
        model_uncertainty_norm=norm_unc,
        liquidity_drag_norm=norm_liq,
        portfolio_es_norm=norm_port,
        portfolio_es_evaluated=has_port_es,
        comparable_domain_key=domain_key,
        objective_records=records,
    )


def _compute_utility(vec: ParetoObjectiveVector, weights: RankingWeightSpec) -> Decimal:
    with _isolated_ranking_decimal_context():
        u = (
            weights.w_net_roc * vec.net_roc_norm
            - weights.w_tail_es * vec.tail_es_norm
            - weights.w_model_uncertainty * vec.model_uncertainty_norm
            - weights.w_liquidity_drag * vec.liquidity_drag_norm
            - weights.w_portfolio_es * vec.portfolio_es_norm
        )
        return _q28(u)


def _order_frontier_with_tie_tolerance(
    *,
    frontier_cids: Sequence[str],
    utilities: Mapping[str, Decimal],
    vectors: Mapping[str, ParetoObjectiveVector],
    tie_tolerance: Decimal,
) -> tuple[list[str], set[str]]:
    """Order one frontier cleanly with deterministic anchored tie-tolerance clustering."""
    raw_sorted = sorted(
        frontier_cids,
        key=lambda cid: (
            -utilities[cid],
            -vectors[cid].net_roc_norm,
            vectors[cid].tail_es_norm,
            vectors[cid].liquidity_drag_norm,
            cid,
        ),
    )
    if not raw_sorted:
        return [], set()

    clusters: list[list[str]] = [[raw_sorted[0]]]
    anchor_u = utilities[raw_sorted[0]]
    with _isolated_ranking_decimal_context():
        for cid in raw_sorted[1:]:
            if abs(anchor_u - utilities[cid]) <= tie_tolerance:
                clusters[-1].append(cid)
            else:
                clusters.append([cid])
                anchor_u = utilities[cid]

    ordered: list[str] = []
    tied_cids: set[str] = set()
    for cl in clusters:
        cl_sorted = sorted(
            cl,
            key=lambda cid: (
                -vectors[cid].net_roc_norm,
                vectors[cid].tail_es_norm,
                vectors[cid].liquidity_drag_norm,
                cid,
            ),
        )
        if len(cl_sorted) > 1:
            tied_cids.update(cl_sorted)
        ordered.extend(cl_sorted)
    return ordered, tied_cids


def _generate_perturbed_weight_specs(
    base: RankingWeightSpec,
    perturbation_pct: Decimal,
) -> tuple[RankingWeightSpec, ...]:
    """Generate deterministic simplex-renormalized weight perturbations around `base`."""
    raw_vals = [
        base.w_net_roc,
        base.w_tail_es,
        base.w_model_uncertainty,
        base.w_liquidity_drag,
        base.w_portfolio_es,
    ]
    if base.calibration_status == WeightCalibrationStatus.SINGLE_RATIO_SORT:
        return ()

    specs: list[RankingWeightSpec] = []
    with _isolated_ranking_decimal_context():
        for idx, w_i in enumerate(raw_vals):
            if w_i <= _ZERO or w_i >= _ONE:
                continue
            for sign in (_NEG_ONE, _ONE):
                new_i = _clip(w_i * (_ONE + sign * perturbation_pct), _ZERO, _ONE)
                rem_target = _ONE - new_i
                other_sum = sum((w_j for j, w_j in enumerate(raw_vals) if j != idx), _ZERO)
                if other_sum <= _ZERO:
                    continue
                scaled: list[Decimal] = []
                for j, w_j in enumerate(raw_vals):
                    if j == idx:
                        scaled.append(new_i)
                    else:
                        scaled.append((w_j / other_sum) * rem_target)
                p_tag = "p" if sign > _ZERO else "m"
                specs.append(
                    RankingWeightSpec.model_construct(
                        weight_calibration_id=f"{base.weight_calibration_id}_pert_{idx}_{p_tag}",
                        calibration_status=base.calibration_status,
                        w_net_roc=scaled[0],
                        w_tail_es=scaled[1],
                        w_model_uncertainty=scaled[2],
                        w_liquidity_drag=scaled[3],
                        w_portfolio_es=scaled[4],
                    )
                )
    return tuple(specs)


def rank_and_select_strategies(
    context: MarketContextSnapshot,
    candidates: CandidateGenerationResult | Sequence[StrategyCandidateSpec],
    evaluations: StrategyEvaluationBatchResult | Sequence[StrategyEvaluationMetrics],
    *,
    ranking_config: StrategyRankingConfig | None = None,
    portfolio_assessments: PortfolioImpactBatchResult
    | Sequence[PortfolioImpactAssessment]
    | None = None,
    prior_rejections: Sequence[StrategyRejectionRecord] = (),
) -> StrategyRankingAndSelectionResult:
    """Rank eligible strategy candidates via 5-objective Pareto frontiers and calibrated utility."""
    if not isinstance(context, MarketContextSnapshot):
        raise StrategyValidationError("context must be a MarketContextSnapshot instance.")
    cfg = StrategyRankingConfig() if ranking_config is None else ranking_config
    if not isinstance(cfg, StrategyRankingConfig):
        raise StrategyValidationError("ranking_config must be a StrategyRankingConfig instance.")
    if (
        context.operating_mode == OperatingMode.LIVE_ANALYTICAL
        and not cfg.require_non_synthetic_in_live
    ):
        raise StrategyDataProvenanceError(
            "LIVE_ANALYTICAL mode forbids disabling require_non_synthetic_in_live."
        )

    with _isolated_ranking_decimal_context():
        eff_weights, cal_avail, is_cal, is_prov, cal_disc, cal_warns = (
            _resolve_calibration_and_weights(config=cfg, context=context)
        )

        ordered_cands, eval_map, port_map, cleaned_prior = _unpack_candidates_and_rejections(
            candidates=candidates,
            evaluations=evaluations,
            portfolio_assessments=portfolio_assessments,
            prior_rejections=prior_rejections,
            context=context,
            config=cfg,
        )

        decisions: list[CandidateEligibilityDecision] = []
        rejections: list[StrategyRejectionRecord] = []
        eligible_triples: list[
            tuple[
                StrategyCandidateSpec, StrategyEvaluationMetrics, PortfolioImpactAssessment | None
            ]
        ] = []

        portfolio_supplied = port_map is not None
        for cand in ordered_cands:
            ev_opt = eval_map.get(cand.candidate_id)
            port_opt = port_map.get(cand.candidate_id) if port_map is not None else None
            dec, rej_opt = _evaluate_candidate_eligibility(
                cand=cand,
                ev=ev_opt,
                port=port_opt,
                portfolio_supplied=portfolio_supplied,
                context=context,
                config=cfg,
            )
            decisions.append(dec)
            if rej_opt is not None:
                rejections.append(rej_opt)
            else:
                assert ev_opt is not None
                eligible_triples.append((cand, ev_opt, port_opt))

        # Check domain & horizon comparability strictly across eligible candidates before ranking.
        vectors_by_id: dict[str, ParetoObjectiveVector] = {}
        eligible_by_id: dict[
            str,
            tuple[
                StrategyCandidateSpec, StrategyEvaluationMetrics, PortfolioImpactAssessment | None
            ],
        ] = {}
        horizons_seen: set[int] = set()
        domain_keys_seen: set[str] = set()

        for cand, ev, port in eligible_triples:
            vec = _build_objective_vector(
                cand=cand,
                ev=ev,
                port=port,
                weights=eff_weights,
                context=context,
            )
            vectors_by_id[cand.candidate_id] = vec
            eligible_by_id[cand.candidate_id] = (cand, ev, port)
            horizons_seen.add(ev.evaluation_horizon_days)
            domain_keys_seen.add(vec.comparable_domain_key)

        if len(domain_keys_seen) > 1:
            raise StrategyRankingError(
                f"Incompatible objective domains across eligible candidates: "
                f"{sorted(domain_keys_seen)}."
            )
        if cfg.require_uniform_evaluation_horizon and len(horizons_seen) > 1:
            raise StrategyRankingError(
                f"Eligible candidates span multiple evaluation horizons {sorted(horizons_seen)} "
                "while require_uniform_evaluation_horizon=True."
            )

        portfolio_assessed_flag = any(
            port is not None and port.portfolio_assessed for _, _, port in eligible_triples
        ) or (port_map is not None and any(p.portfolio_assessed for p in port_map.values()))

        selected_entries: list[RankedStrategyEntry] = []
        alternative_entries: list[RankedStrategyEntry] = []
        frontiers: tuple[tuple[str, ...], ...] = ()

        if vectors_by_id:
            frontiers = assign_pareto_frontiers(
                vectors_by_id, tolerance=cfg.pareto_dominance_tolerance
            )
            front_rank_by_id: dict[str, int] = {}
            for f_idx, f_cids in enumerate(frontiers, start=1):
                for cid in f_cids:
                    front_rank_by_id[cid] = f_idx

            sorted_eligible_ids = sorted(vectors_by_id.keys())
            dominated_by_map: dict[str, tuple[str, ...]] = {}
            dominates_map: dict[str, tuple[str, ...]] = {}
            for cid_a in sorted_eligible_ids:
                dom_by: list[str] = []
                doms: list[str] = []
                va = vectors_by_id[cid_a]
                for cid_b in sorted_eligible_ids:
                    if cid_a == cid_b:
                        continue
                    vb = vectors_by_id[cid_b]
                    if compute_pareto_dominance(vb, va, tolerance=cfg.pareto_dominance_tolerance):
                        dom_by.append(cid_b)
                    elif compute_pareto_dominance(va, vb, tolerance=cfg.pareto_dominance_tolerance):
                        doms.append(cid_b)
                dominated_by_map[cid_a] = tuple(dom_by)
                dominates_map[cid_a] = tuple(doms)

            utilities = {
                cid: _compute_utility(vectors_by_id[cid], eff_weights)
                for cid in sorted_eligible_ids
            }

            # Pure utility rank (independent of front, useful diagnostic alongside Pareto rank)
            pure_util_order, _ = _order_frontier_with_tie_tolerance(
                frontier_cids=sorted_eligible_ids,
                utilities=utilities,
                vectors=vectors_by_id,
                tie_tolerance=cfg.utility_tie_tolerance,
            )
            util_rank_by_id = {cid: idx for idx, cid in enumerate(pure_util_order, start=1)}

            overall_order: list[str] = []
            tied_all: set[str] = set()
            neighbor_min_gap: dict[str, Decimal] = {}
            for f_cids in frontiers:
                f_ord, f_tied = _order_frontier_with_tie_tolerance(
                    frontier_cids=f_cids,
                    utilities=utilities,
                    vectors=vectors_by_id,
                    tie_tolerance=cfg.utility_tie_tolerance,
                )
                f_util_ord = sorted(f_cids, key=lambda c: (-utilities[c], c))
                tied_all.update(f_tied)
                for idx, cid in enumerate(f_util_ord):
                    gaps: list[Decimal] = []
                    if idx > 0:
                        gaps.append(abs(utilities[cid] - utilities[f_util_ord[idx - 1]]))
                    if idx + 1 < len(f_util_ord):
                        gaps.append(abs(utilities[cid] - utilities[f_util_ord[idx + 1]]))
                    neighbor_min_gap[cid] = min(gaps) if gaps else _ONE
                overall_order.extend(f_ord)

            base_pos = {cid: idx for idx, cid in enumerate(overall_order, start=1)}
            min_pos = dict(base_pos)
            max_pos = dict(base_pos)
            for p_ws in _generate_perturbed_weight_specs(eff_weights, cfg.weight_perturbation_pct):
                p_utils = {
                    cid: _compute_utility(vectors_by_id[cid], p_ws) for cid in sorted_eligible_ids
                }
                p_order: list[str] = []
                for f_cids in frontiers:
                    pf_ord, _ = _order_frontier_with_tie_tolerance(
                        frontier_cids=f_cids,
                        utilities=p_utils,
                        vectors=vectors_by_id,
                        tie_tolerance=cfg.utility_tie_tolerance,
                    )
                    p_order.extend(pf_ord)
                for pos, cid in enumerate(p_order, start=1):
                    min_pos[cid] = min(min_pos[cid], pos)
                    max_pos[cid] = max(max_pos[cid], pos)

            dec_by_id = {d.candidate_id: d for d in decisions}
            sel_rank_counter = 0

            for overall_idx, cid in enumerate(overall_order, start=1):
                cand, ev, port = eligible_by_id[cid]
                vec = vectors_by_id[cid]
                f_rank = front_rank_by_id[cid]
                is_eff = f_rank == 1
                spread = max_pos[cid] - min_pos[cid]
                low_sep = spread > 0 or (neighbor_min_gap[cid] <= cfg.low_separation_threshold)

                score = StrategyScoreBreakdown(
                    candidate_id=cid,
                    family=cand.family,
                    effective_weight_spec=eff_weights,
                    calibration_availability=cal_avail,
                    is_empirically_calibrated=is_cal,
                    is_provisional=is_prov,
                    objectives=vec,
                    pareto_front_rank=f_rank,
                    is_pareto_efficient=is_eff,
                    dominated_by_ids=dominated_by_map[cid],
                    dominates_ids=dominates_map[cid],
                    composite_utility=utilities[cid],
                    utility_rank=util_rank_by_id[cid],
                    weight_sensitivity_rank_spread=spread,
                    low_rank_separation=low_sep,
                    tie_break_applied=cid in tied_all,
                )

                entry_warns: list[str] = list(ev.warnings)
                if port is not None:
                    entry_warns.extend(port.warnings)
                if low_sep:
                    entry_warns.append(
                        f"LOW_RANK_SEPARATION: sensitivity_spread={spread}, "
                        f"min_neighbor_utility_gap={neighbor_min_gap[cid]}."
                    )
                if is_prov:
                    entry_warns.append(
                        f"PROVISIONAL_RANKING ({cal_avail.value}): not empirically calibrated."
                    )
                dedup_entry_warns = tuple(dict.fromkeys(entry_warns))

                eligible_for_sel = is_eff or (not cfg.select_only_pareto_efficient)
                if eligible_for_sel and sel_rank_counter < cfg.top_k:
                    sel_rank_counter += 1
                    rec_status = RecommendationStatus.RECOMMENDED_ANALYTICAL
                    sel_rank: int | None = sel_rank_counter
                    excl_code: RejectionReasonCode | None = None
                    sel_reason = (
                        f"Selected rank {sel_rank_counter}/{cfg.top_k} (Pareto front {f_rank}, "
                        f"utility={utilities[cid]}, {cal_avail.value})."
                    )
                    entry = RankedStrategyEntry(
                        candidate=cand,
                        evaluation=ev,
                        portfolio_impact=port,
                        eligibility=dec_by_id[cid],
                        score=score,
                        recommendation_status=rec_status,
                        selection_rank=sel_rank,
                        overall_eligible_rank=overall_idx,
                        selection_reason=sel_reason,
                        exclusion_reason_code=excl_code,
                        warnings=dedup_entry_warns,
                    )
                    selected_entries.append(entry)
                else:
                    rec_status = RecommendationStatus.ALTERNATIVE_ELIGIBLE
                    sel_rank = None
                    if not is_eff and cfg.select_only_pareto_efficient:
                        excl_code = RejectionReasonCode.DOMINATED_ON_RISK_RETURN
                        sel_reason = (
                            f"Pareto-dominated on front {f_rank} by "
                            f"{', '.join(dominated_by_map[cid][:3])}; excluded from primary "
                            "selection."
                        )
                    elif not is_eff:
                        excl_code = RejectionReasonCode.DOMINATED_ON_RISK_RETURN
                        sel_reason = (
                            f"Beyond top_k={cfg.top_k} and Pareto-dominated on front {f_rank}."
                        )
                    else:
                        excl_code = RejectionReasonCode.SELECTION_CAPACITY_EXCEEDED
                        sel_reason = (
                            f"Pareto-efficient alternative on front 1 excluded due to "
                            f"top_k={cfg.top_k} selection limit."
                        )
                    entry = RankedStrategyEntry(
                        candidate=cand,
                        evaluation=ev,
                        portfolio_impact=port,
                        eligibility=dec_by_id[cid],
                        score=score,
                        recommendation_status=rec_status,
                        selection_rank=sel_rank,
                        overall_eligible_rank=overall_idx,
                        selection_reason=sel_reason,
                        exclusion_reason_code=excl_code,
                        warnings=dedup_entry_warns,
                    )
                    alternative_entries.append(entry)

        ranked_entries = (*selected_entries, *alternative_entries)
        ordered_rejections = tuple(
            sorted(
                rejections,
                key=lambda r: (
                    r.candidate_id,
                    r.reason_code.value,
                    r.family.value if r.family is not None else "",
                    r.detail,
                ),
            )
        )

        origins: set[EpistemicOriginTag] = set(context.provenance.data_origins)
        is_synth = context.provenance.is_synthetic
        for cand, ev, port in eligible_triples:
            origins.update(cand.data_origins)
            origins.update(ev.data_origins)
            is_synth = is_synth or cand.is_synthetic or ev.is_synthetic
            if port is not None:
                origins.update(port.data_origins)
                is_synth = is_synth or port.is_synthetic
        if is_synth:
            origins.add(EpistemicOriginTag.SYNTHETIC_TEST)
        sorted_origins = tuple(sorted(origins, key=lambda o: o.value))

        result_warns: list[str] = [*cal_warns]
        if not ordered_cands:
            result_warns.append("No candidate strategies supplied to ranking engine.")
        elif not ranked_entries:
            result_warns.append("All candidate strategies failed hard/portfolio eligibility gates.")
        dedup_res_warns = tuple(dict.fromkeys(result_warns))

        cfg_chk = compute_strategy_sha256(cfg.model_dump(mode="json"))
        rid = (
            "rnk_"
            + compute_strategy_sha256(
                {
                    "ctx": context.context_checksum_sha256,
                    "cfg": cfg_chk,
                    "cids": [
                        (
                            c.candidate_id,
                            eval_map[c.candidate_id].metrics_checksum_sha256
                            if c.candidate_id in eval_map
                            else None,
                            port_map[c.candidate_id].assessment_checksum_sha256
                            if (port_map is not None and c.candidate_id in port_map)
                            else None,
                        )
                        for c in ordered_cands
                    ],
                    "cal": cal_avail.value,
                }
            )[:16]
        )

        def _entry_hash_sig(e: RankedStrategyEntry) -> tuple[object, ...]:
            return (
                e.candidate.candidate_id,
                e.selection_rank,
                e.score.pareto_front_rank,
                str(e.score.composite_utility),
                e.score.weight_sensitivity_rank_spread,
                e.score.low_rank_separation,
                e.score.tie_break_applied,
                [str(x) for x in e.score.objectives.maximizing_tuple()],
            )

        res_chk = compute_strategy_sha256(
            {
                "rid": rid,
                "port_assessed": portfolio_assessed_flag,
                "weight_id": eff_weights.weight_calibration_id,
                "selected": [_entry_hash_sig(e) for e in selected_entries],
                "alternatives": [_entry_hash_sig(e) for e in alternative_entries],
                "rejections": [
                    (r.candidate_id, r.reason_code.value, r.detail) for r in ordered_rejections
                ],
                "prior_rejections": [
                    (r.candidate_id, r.reason_code.value, r.detail) for r in cleaned_prior
                ],
                "frontiers": [list(f) for f in frontiers],
            }
        )

        assumptions = (
            "Invariant candidate-independent 5-objective normalization without cross-pool scaling.",
            f"Pareto dominance tolerance={cfg.pareto_dominance_tolerance}; "
            f"utility tie tolerance={cfg.utility_tie_tolerance}.",
            "Research-only analytical ranking & selection; zero trading authorization.",
        )

        return StrategyRankingAndSelectionResult(
            ranking_id=rid,
            as_of_utc=context.as_of_utc,
            operating_mode=context.operating_mode,
            market_context_id=context.context_id,
            market_context_checksum_sha256=context.context_checksum_sha256,
            ranking_config_checksum_sha256=cfg_chk,
            result_checksum_sha256=res_chk,
            effective_weight_spec=eff_weights,
            calibration_availability=cal_avail,
            is_empirically_calibrated=is_cal,
            is_provisional=is_prov,
            calibration_disclosure=cal_disc,
            portfolio_assessed=portfolio_assessed_flag,
            total_candidates_input=len(ordered_cands),
            eligible_count=len(ranked_entries),
            pareto_front_1_count=len(frontiers[0]) if frontiers else 0,
            selected_count=len(selected_entries),
            rejected_count=len(ordered_rejections),
            selected=tuple(selected_entries),
            alternatives=tuple(alternative_entries),
            ranked_entries=ranked_entries,
            eligibility_decisions=tuple(decisions),
            rejections=ordered_rejections,
            prior_rejections=cleaned_prior,
            frontiers=frontiers,
            data_origins=sorted_origins,
            is_synthetic=is_synth,
            warnings=dedup_res_warns,
            assumptions_notes=assumptions,
        )

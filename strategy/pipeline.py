"""Unified Strategy Intelligence Pipeline (Orchestration Layer, Phase 12.8).

Coordinates Phases 12.2-12.7 into a single deterministic, auditable, research-only
workflow without duplicating stage logic, mutating upstream artifacts, or claiming
empirical validation or live trading authority without verified evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.events.causal_view import CausalDataView
from backtesting.execution.fees import VersionedFeeScheduleRegistry
from backtesting.risk_validation.models import AlignedRiskSeries
from core.enums import SettlementType
from core.exceptions import OptionsLabError
from core.models.asset import UnderlyingAsset
from core.models.covariance import AlignedFactorReturns, CovarianceMatrixSpec
from core.models.market_data import HistoricalOHLCVSeries, OptionChainSnapshot, UnderlyingQuote
from core.models.option import OptionContract
from core.models.portfolio import Portfolio
from core.models.portfolio_risk import (
    PortfolioHistoricalVarConfig,
    PortfolioMonteCarloConfig,
    PortfolioParametricVarConfig,
)
from core.models.portfolio_stress import PortfolioStressScenario, StressScenarioSet
from core.models.portfolio_valuation import PortfolioMarketSnapshot
from core.validators import CALCULATION_DECIMAL_PRECISION
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import (
    HistoricalOptionChainSnapshot,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.historical.storage import HistoricalRepository
from market_data.instruments import InstrumentRegistry
from ml.calibration.models import CalibratedForecastOutput
from ml.monitoring.models import MonitoringReport
from ml.regimes.models import RegimeInferenceResult
from ml.registry.models import ModelVersionRecord
from ml.validation.enums import EmpiricalValidationStatus
from ml.validation.models import ComprehensiveWalkForwardReport
from strategy.context import build_market_context
from strategy.enums import (
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    ExplanationCompletenessStatus,
    OperatingMode,
    PipelineOutcomeStatus,
    PipelineStageName,
    PipelineStageStatus,
    RejectionReasonCode,
    StrategyValidationVerdict,
)
from strategy.evaluator import evaluate_strategy_candidates
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyEngineError,
    StrategyEvaluationError,
    StrategyPortfolioError,
    StrategyResourceLimitError,
    StrategyStaleDataError,
    StrategyValidationError,
)
from strategy.explainer import explain_ranking_and_selection
from strategy.generator import generate_strategy_candidates
from strategy.models import (
    STRATEGY_SCHEMA_VERSION,
    CandidateGenerationResult,
    ChainQuoteUniverse,
    MarketContextSnapshot,
    PortfolioImpactBatchResult,
    RankedStrategyEntry,
    RepositoryDataAvailabilityReport,
    StrategyEngineConfig,
    StrategyEvaluationBatchResult,
    StrategyExplanationReport,
    StrategyPipelineRequest,
    StrategyPipelineResult,
    StrategyPipelineStageRecord,
    StrategyRankingAndSelectionResult,
    StrategyRejectionRecord,
    StrategyValidationReport,
    StrategyValidationRequest,
    compute_strategy_pipeline_result_checksum,
    compute_strategy_sha256,
)
from strategy.portfolio_overlay import assess_portfolio_compatibility_batch
from strategy.ranking import rank_and_select_strategies
from strategy.validation import assess_empirical_data_availability, validate_strategy_evidence

__all__ = [
    "generate_strategy_recommendations",
    "run_strategy_pipeline",
]


def _run_stage[T](stage: PipelineStageName, fn: Callable[[], T]) -> T:
    """Execute one pipeline stage, preserving typed OptionsLab errors cleanly."""
    try:
        return fn()
    except OptionsLabError:
        raise
    except Exception as exc:
        raise StrategyEngineError(
            f"Internal execution failure in pipeline stage {stage.value}: {exc}"
        ) from exc


def _dedupe_texts(items: Sequence[str], *, limit: int = 128) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        txt = raw.strip()[:512]
        if not txt or txt in seen:
            continue
        seen.add(txt)
        out.append(txt)
        if len(out) >= limit:
            break
    return tuple(out)


def _dedupe_rejections(
    items: Sequence[StrategyRejectionRecord],
) -> tuple[StrategyRejectionRecord, ...]:
    seen: set[tuple[str, str, str, str]] = set()
    ordered = sorted(
        items,
        key=lambda r: (
            r.candidate_id,
            r.reason_code.value,
            r.family.value if r.family is not None else "",
            r.detail,
        ),
    )
    out: list[StrategyRejectionRecord] = []
    for r in ordered:
        sig = (
            r.candidate_id,
            r.reason_code.value,
            r.family.value if r.family is not None else "",
            r.detail,
        )
        if sig not in seen:
            seen.add(sig)
            out.append(r)
    return tuple(out)


def _epistemic_to_data_origins(
    origins: Sequence[EpistemicOriginTag],
    *,
    is_synthetic: bool = False,
) -> tuple[DataOrigin, ...]:
    mapped: set[DataOrigin] = set()
    for tag in origins:
        if tag == EpistemicOriginTag.SYNTHETIC_TEST:
            mapped.add(DataOrigin.SYNTHETIC)
        elif tag == EpistemicOriginTag.OBSERVED_L1:
            mapped.add(DataOrigin.OBSERVED)
        elif tag == EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT:
            mapped.add(DataOrigin.EXCHANGE_SETTLEMENT)
    if is_synthetic:
        mapped.add(DataOrigin.SYNTHETIC)
    return tuple(sorted(mapped, key=lambda o: o.value))


def _context_block_rejections(
    context: MarketContextSnapshot,
) -> tuple[StrategyRejectionRecord, ...]:
    reasons = context.eligibility.rejection_reasons
    prereqs = context.eligibility.missing_prerequisites
    detail_base = (
        "; ".join(prereqs) if prereqs else f"Context status {context.context_status.value}"
    )
    if not reasons:
        return (
            StrategyRejectionRecord(
                candidate_id=context.context_id,
                family=None,
                reason_code=RejectionReasonCode.INVALID_MARKET_CONTEXT,
                detail=detail_base[:512],
                observed_value=context.context_status.value,
                threshold_value="ELIGIBLE_CONTEXT",
            ),
        )
    return tuple(
        StrategyRejectionRecord(
            candidate_id=context.context_id,
            family=None,
            reason_code=rc,
            detail=detail_base[:512],
            observed_value=context.context_status.value,
            threshold_value="ELIGIBLE_CONTEXT",
        )
        for rc in reasons
    )


def _finalize_result(
    *,
    request: StrategyPipelineRequest,
    outcome_status: PipelineOutcomeStatus,
    is_partial: bool,
    market_context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse | None,
    gen_res: CandidateGenerationResult | None,
    eval_batch: StrategyEvaluationBatchResult | None,
    port_batch: PortfolioImpactBatchResult | None,
    ranking_res: StrategyRankingAndSelectionResult | None,
    expl_report: StrategyExplanationReport | None,
    data_availability: RepositoryDataAvailabilityReport | None,
    validation_report: StrategyValidationReport | None,
    stage_records: Mapping[PipelineStageName, StrategyPipelineStageRecord],
    rejections: Sequence[StrategyRejectionRecord],
    assumptions: Sequence[str],
    warnings: Sequence[str],
) -> StrategyPipelineResult:
    origins: set[EpistemicOriginTag] = set(market_context.provenance.data_origins)
    is_synth = market_context.provenance.is_synthetic
    if gen_res is not None:
        origins.update(gen_res.data_origins)
        is_synth = is_synth or gen_res.is_synthetic
    if eval_batch is not None:
        origins.update(eval_batch.data_origins)
        is_synth = is_synth or eval_batch.is_synthetic
    if port_batch is not None:
        origins.update(port_batch.data_origins)
        is_synth = is_synth or port_batch.is_synthetic
    if ranking_res is not None:
        origins.update(ranking_res.data_origins)
        is_synth = is_synth or ranking_res.is_synthetic
    if expl_report is not None:
        origins.update(expl_report.data_origins)
        is_synth = is_synth or expl_report.is_synthetic
    if validation_report is not None:
        origins.update(validation_report.epistemic_origins)
        is_synth = is_synth or validation_report.is_synthetic
    if is_synth:
        origins.add(EpistemicOriginTag.SYNTHETIC_TEST)

    sorted_origins = tuple(sorted(origins, key=lambda o: o.value))

    if is_synth:
        emp_status = EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
    elif validation_report is not None:
        emp_status = validation_report.empirical_status
    else:
        emp_status = EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING

    recommendations: tuple[RankedStrategyEntry, ...] = (
        ranking_res.selected if ranking_res is not None else ()
    )
    alternatives: tuple[RankedStrategyEntry, ...] = (
        ranking_res.alternatives if ranking_res is not None else ()
    )

    family_matches_validation = (
        validation_report is not None
        and bool(recommendations)
        and all(
            rec.candidate.family == validation_report.strategy_family for rec in recommendations
        )
    )
    is_emp_validated = (
        not is_synth
        and validation_report is not None
        and validation_report.verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED
        and emp_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        and family_matches_validation
    )

    cfg_chk = compute_strategy_sha256(request.engine_config.model_dump(mode="json"))
    pipeline_id = (
        "pipe_"
        + compute_strategy_sha256(
            {
                "req_id": request.request_id,
                "ctx": market_context.context_checksum_sha256,
                "cfg": cfg_chk,
                "outcome": outcome_status.value,
                "gen": gen_res.result_checksum_sha256 if gen_res is not None else None,
                "eval": eval_batch.batch_checksum_sha256 if eval_batch is not None else None,
                "port": port_batch.batch_checksum_sha256 if port_batch is not None else None,
                "rank": ranking_res.result_checksum_sha256 if ranking_res is not None else None,
                "expl": expl_report.report_checksum_sha256 if expl_report is not None else None,
                "val": (
                    validation_report.report_checksum_sha256
                    if validation_report is not None
                    else None
                ),
            }
        )[:16]
    )

    ordered_stages = {st: stage_records[st] for st in PipelineStageName}
    dedup_rejs = _dedupe_rejections(rejections)
    dedup_assumptions = _dedupe_texts(assumptions)
    dedup_warnings = _dedupe_texts(warnings)

    draft = StrategyPipelineResult.model_construct(
        pipeline_id=pipeline_id,
        request_id=request.request_id,
        schema_version=STRATEGY_SCHEMA_VERSION,
        as_of_utc=request.as_of_utc,
        operating_mode=request.engine_config.operating_mode,
        outcome_status=outcome_status,
        is_partial=is_partial,
        market_context=market_context,
        chain_universe_checksum_sha256=(
            chain_universe.universe_checksum_sha256 if chain_universe is not None else None
        ),
        generation_id=gen_res.generation_id if gen_res is not None else None,
        generation_result_checksum_sha256=(
            gen_res.result_checksum_sha256 if gen_res is not None else None
        ),
        evaluation_batch_id=eval_batch.batch_id if eval_batch is not None else None,
        evaluation_batch_checksum_sha256=(
            eval_batch.batch_checksum_sha256 if eval_batch is not None else None
        ),
        portfolio_batch_id=port_batch.batch_id if port_batch is not None else None,
        portfolio_batch_checksum_sha256=(
            port_batch.batch_checksum_sha256 if port_batch is not None else None
        ),
        portfolio_assessed=ranking_res.portfolio_assessed if ranking_res is not None else False,
        ranking_id=ranking_res.ranking_id if ranking_res is not None else None,
        ranking_result_checksum_sha256=(
            ranking_res.result_checksum_sha256 if ranking_res is not None else None
        ),
        calibration_availability=(
            ranking_res.calibration_availability if ranking_res is not None else None
        ),
        is_empirically_calibrated_ranking=(
            ranking_res.is_empirically_calibrated if ranking_res is not None else False
        ),
        is_provisional_ranking=(ranking_res.is_provisional if ranking_res is not None else True),
        recommendations=recommendations,
        alternatives=alternatives,
        rejections=dedup_rejs,
        explanation_report=expl_report,
        data_availability=data_availability,
        validation_report=validation_report,
        stage_records=ordered_stages,
        data_origins=sorted_origins,
        is_synthetic=is_synth,
        empirical_validation_status=emp_status,
        is_empirically_validated=is_emp_validated,
        assumptions_and_disclosures=dedup_assumptions,
        warnings=dedup_warnings,
        research_only=True,
        live_trading_authorized=False,
        pipeline_checksum_sha256="0" * 64,
    )
    chk = compute_strategy_pipeline_result_checksum(draft)
    return StrategyPipelineResult.model_validate(
        {
            **draft.model_dump(mode="python"),
            "pipeline_checksum_sha256": chk,
        }
    )


def _assess_stage8_validation(
    *,
    request: StrategyPipelineRequest,
    context: MarketContextSnapshot,
    gen_res: CandidateGenerationResult | None,
    eval_batch: StrategyEvaluationBatchResult | None,
    port_batch: PortfolioImpactBatchResult | None,
    ranking_res: StrategyRankingAndSelectionResult | None,
    expl_report: StrategyExplanationReport | None,
) -> tuple[
    RepositoryDataAvailabilityReport,
    StrategyValidationReport | None,
    StrategyPipelineStageRecord,
    list[str],
]:
    engine_cfg = request.engine_config
    warnings: list[str] = []

    if request.validation_request is not None:
        v_req = request.validation_request
        pipeline_avail = _run_stage(
            PipelineStageName.EMPIRICAL_VALIDATION,
            lambda: assess_empirical_data_availability(
                as_of_utc=request.as_of_utc,
                historical_repository=request.historical_repository,
                fee_schedule_count=len(request.fee_registry.schedules),
                margin_schedule_count=len(request.margin_registry.schedules),
                calibration_evidence=engine_cfg.ranking_config.calibration_evidence,
                ml_provenance=tuple(context.provenance.model_provenance_by_target.values()),
                data_origins=_epistemic_to_data_origins(
                    context.provenance.data_origins,
                    is_synthetic=context.provenance.is_synthetic,
                ),
            ),
        )
        if v_req.data_availability.is_empirical_ready and (
            (request.historical_repository is not None and not pipeline_avail.is_empirical_ready)
            or not pipeline_avail.has_fee_schedules
            or not pipeline_avail.has_margin_schedules
            or not pipeline_avail.has_valid_ml_artifacts
            or (
                engine_cfg.ranking_config.calibration_evidence is not None
                and not pipeline_avail.has_valid_empirical_calibration
            )
            or context.provenance.is_synthetic
        ):
            raise StrategyDataProvenanceError(
                "validation_request.data_availability claims is_empirical_ready=True but "
                "conflicts with pipeline repository, schedule, ML, calibration, or synthetic state."
            )

        ctx_models = context.provenance.model_provenance_by_target
        if ctx_models:
            req_ml_keys = {(m.target_key, m.model_id, m.version_id): m for m in v_req.ml_provenance}
            for tkey, mprov in ctx_models.items():
                matched = req_ml_keys.get((tkey, mprov.model_id, mprov.version_id))
                if matched is None:
                    raise StrategyDataProvenanceError(
                        f"Context ML provenance '{tkey}:{mprov.model_id}@{mprov.version_id}' "
                        "is missing from validation_request.ml_provenance."
                    )
                if matched != mprov:
                    raise StrategyDataProvenanceError(
                        f"Context ML provenance '{tkey}' conflicts with validation_request."
                    )

        cal_ev = engine_cfg.ranking_config.calibration_evidence
        if cal_ev is not None and v_req.calibration_evidence != cal_ev:
            raise StrategyDataProvenanceError(
                "ranking_config.calibration_evidence mismatches "
                "validation_request.calibration_evidence."
            )

        val_rep = _run_stage(
            PipelineStageName.EMPIRICAL_VALIDATION,
            lambda: validate_strategy_evidence(
                v_req,
                raw_risk_series=request.raw_risk_series,
                causal_view=request.causal_view,
            ),
        )
        data_avail = val_rep.data_availability
        is_any_synth = (
            context.provenance.is_synthetic
            or (gen_res is not None and gen_res.is_synthetic)
            or (eval_batch is not None and eval_batch.is_synthetic)
            or (port_batch is not None and port_batch.is_synthetic)
            or (ranking_res is not None and ranking_res.is_synthetic)
            or (expl_report is not None and expl_report.is_synthetic)
            or val_rep.is_synthetic
        )
        if engine_cfg.operating_mode == OperatingMode.LIVE_ANALYTICAL and is_any_synth:
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL pipeline prohibits synthetic validation evidence."
            )

        rec_list = ranking_res.selected if ranking_res is not None else ()
        recs_match_val_family = bool(rec_list) and all(
            rec.candidate.family == val_rep.strategy_family for rec in rec_list
        )
        if rec_list and not recs_match_val_family:
            warnings.append(
                f"EMPIRICAL_VALIDATION_FAMILY_MISMATCH: recommendations include strategies "
                f"outside validated family '{val_rep.strategy_family.value}'; "
                "is_empirically_validated remains False."
            )

        if engine_cfg.require_empirical_validation and (
            val_rep.verdict != StrategyValidationVerdict.EMPIRICALLY_VALIDATED
            or is_any_synth
            or val_rep.empirical_status
            != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            or (bool(rec_list) and not recs_match_val_family)
        ):
            raise StrategyValidationError(
                "require_empirical_validation=True requires non-synthetic EMPIRICALLY_VALIDATED "
                f"evidence matching recommended families; got verdict={val_rep.verdict.value}, "
                f"is_synthetic={is_any_synth}, family_match={recs_match_val_family}."
            )
        st_status = (
            PipelineStageStatus.COMPLETED
            if (
                val_rep.verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED
                and not is_any_synth
                and (not rec_list or recs_match_val_family)
            )
            else PipelineStageStatus.COMPLETED_WITH_WARNINGS
        )
        warnings.extend(val_rep.warnings)
        if val_rep.verdict != StrategyValidationVerdict.EMPIRICALLY_VALIDATED:
            warnings.append(
                f"EMPIRICAL_VALIDATION_{val_rep.verdict.value}: "
                "strategy execution does not establish empirical trading performance."
            )
        stage_rec = StrategyPipelineStageRecord(
            stage=PipelineStageName.EMPIRICAL_VALIDATION,
            status=st_status,
            artifact_id=val_rep.validation_id,
            artifact_checksum_sha256=val_rep.report_checksum_sha256,
            summary=(
                f"Empirical validation completed with verdict={val_rep.verdict.value}, "
                f"empirical_status={val_rep.empirical_status.value}."
            ),
            warnings=_dedupe_texts(val_rep.warnings, limit=16),
        )
        return data_avail, val_rep, stage_rec, warnings

    # Assess available repository/artifact evidence honestly without fabricating backtests.
    data_avail = _run_stage(
        PipelineStageName.EMPIRICAL_VALIDATION,
        lambda: assess_empirical_data_availability(
            as_of_utc=request.as_of_utc,
            historical_repository=request.historical_repository,
            fee_schedule_count=len(request.fee_registry.schedules),
            margin_schedule_count=len(request.margin_registry.schedules),
            calibration_evidence=engine_cfg.ranking_config.calibration_evidence,
            ml_provenance=tuple(context.provenance.model_provenance_by_target.values()),
            data_origins=_epistemic_to_data_origins(
                context.provenance.data_origins,
                is_synthetic=context.provenance.is_synthetic,
            ),
        ),
    )
    if engine_cfg.require_empirical_validation:
        raise StrategyValidationError(
            "require_empirical_validation=True requires an explicit StrategyValidationRequest "
            "producing EMPIRICALLY_VALIDATED evidence."
        )
    warnings.append(
        "EMPIRICAL_VALIDATION_UNAVAILABLE: Stage 12.8 pipeline execution verifies software "
        "integration only and does not establish empirical performance or profitability."
    )
    stage_rec = StrategyPipelineStageRecord(
        stage=PipelineStageName.EMPIRICAL_VALIDATION,
        status=PipelineStageStatus.UNAVAILABLE,
        artifact_id=None,
        artifact_checksum_sha256=None,
        summary=(
            f"Walk-forward empirical validation request not provided; {data_avail.disclosure}"
        )[:512],
        warnings=(data_avail.disclosure,) if data_avail.disclosure else (),
    )
    return data_avail, None, stage_rec, warnings


def run_strategy_pipeline(request: StrategyPipelineRequest) -> StrategyPipelineResult:
    """Execute the unified Phase 12 strategy recommendation & validation pipeline."""
    if not isinstance(request, StrategyPipelineRequest):
        raise StrategyValidationError("request must be a StrategyPipelineRequest instance.")

    with localcontext(Context(prec=CALCULATION_DECIMAL_PRECISION, rounding=ROUND_HALF_EVEN)):
        return _run_strategy_pipeline_impl(request)


def _run_strategy_pipeline_impl(request: StrategyPipelineRequest) -> StrategyPipelineResult:
    cfg = request.engine_config
    req_chk = compute_strategy_sha256(
        {
            "request_id": request.request_id,
            "as_of_utc": request.as_of_utc,
            "risk_free_rate": request.risk_free_rate,
            "engine_config": cfg.model_dump(mode="json"),
        }
    )
    stage_records: dict[PipelineStageName, StrategyPipelineStageRecord] = {
        PipelineStageName.REQUEST_VALIDATION: StrategyPipelineStageRecord(
            stage=PipelineStageName.REQUEST_VALIDATION,
            status=PipelineStageStatus.COMPLETED,
            artifact_id=request.request_id,
            artifact_checksum_sha256=req_chk,
            summary=(
                f"Validated StrategyPipelineRequest for mode={cfg.operating_mode.value} "
                f"at {request.as_of_utc.isoformat()}."
            ),
        )
    }

    assumptions: list[str] = [
        "Research-only analytical strategy pipeline; zero live trading or broker authority.",
        "Physical (P) return/risk expectations remain separated from risk-neutral (Q) pricing.",
    ]
    warnings: list[str] = []

    # Stage 2: Market Context
    context, chain_universe = _run_stage(
        PipelineStageName.MARKET_CONTEXT,
        lambda: build_market_context(
            request.underlying_quote,
            request.option_chain,
            as_of_utc=request.as_of_utc,
            risk_free_rate=request.risk_free_rate,
            freshness_config=cfg.freshness_config,
            operating_mode=cfg.operating_mode,
            underlying_asset=request.underlying_asset,
            market_data_origin=request.market_data_origin,
            historical_bars=request.historical_bars,
            option_contracts=request.option_contracts,
            historical_contracts=request.historical_contracts,
            settlement_types_by_contract=request.settlement_types_by_contract,
            regime_result=request.regime_result,
            forecast_outputs=request.forecast_outputs,
            model_versions=request.model_versions,
            validation_reports=request.validation_reports,
            monitoring_reports=request.monitoring_reports,
            instrument_registry=request.instrument_registry,
            calendar=request.calendar,
            context_id=request.context_id,
            fail_on_ineligible=False,
        ),
    )

    context_ineligible = (
        not context.eligibility.is_eligible_for_recommendation_generation or chain_universe is None
    )
    if context_ineligible:
        if cfg.fail_on_ineligible_context or cfg.generation_config.fail_on_ineligible_context:
            prereq_msg = (
                "; ".join(context.eligibility.missing_prerequisites)
                or f"MarketContext ineligible ({context.context_status.value})."
            )
            if RejectionReasonCode.STALE_MARKET_DATA in context.eligibility.rejection_reasons:
                raise StrategyStaleDataError(prereq_msg)
            raise StrategyContextError(prereq_msg)

        ctx_rejs = _context_block_rejections(context)
        stage_records[PipelineStageName.MARKET_CONTEXT] = StrategyPipelineStageRecord(
            stage=PipelineStageName.MARKET_CONTEXT,
            status=PipelineStageStatus.BLOCKED,
            artifact_id=context.context_id,
            artifact_checksum_sha256=context.context_checksum_sha256,
            summary=(
                f"MarketContext blocked ({context.context_status.value}); "
                "downstream recommendation stages skipped."
            ),
            warnings=_dedupe_texts(context.eligibility.missing_prerequisites, limit=16),
        )
        for skipped_stage in (
            PipelineStageName.CANDIDATE_GENERATION,
            PipelineStageName.QUANTITATIVE_EVALUATION,
            PipelineStageName.PORTFOLIO_OVERLAY,
            PipelineStageName.RANKING_AND_SELECTION,
            PipelineStageName.EXPLANATION,
        ):
            stage_records[skipped_stage] = StrategyPipelineStageRecord(
                stage=skipped_stage,
                status=PipelineStageStatus.SKIPPED,
                summary=f"Skipped because MarketContext is {context.context_status.value}.",
            )

        data_avail, val_rep, stage8_rec, stage8_warns = _assess_stage8_validation(
            request=request,
            context=context,
            gen_res=None,
            eval_batch=None,
            port_batch=None,
            ranking_res=None,
            expl_report=None,
        )
        stage_records[PipelineStageName.EMPIRICAL_VALIDATION] = stage8_rec
        warnings.extend(context.eligibility.missing_prerequisites)
        warnings.extend(stage8_warns)

        return _finalize_result(
            request=request,
            outcome_status=PipelineOutcomeStatus.BLOCKED_INVALID_CONTEXT,
            is_partial=False,
            market_context=context,
            chain_universe=chain_universe,
            gen_res=None,
            eval_batch=None,
            port_batch=None,
            ranking_res=None,
            expl_report=None,
            data_availability=data_avail,
            validation_report=val_rep,
            stage_records=stage_records,
            rejections=ctx_rejs,
            assumptions=assumptions,
            warnings=warnings,
        )

    assert chain_universe is not None
    stage_records[PipelineStageName.MARKET_CONTEXT] = StrategyPipelineStageRecord(
        stage=PipelineStageName.MARKET_CONTEXT,
        status=(
            PipelineStageStatus.COMPLETED_WITH_WARNINGS
            if context.eligibility.model_evidence_notes
            else PipelineStageStatus.COMPLETED
        ),
        artifact_id=context.context_id,
        artifact_checksum_sha256=context.context_checksum_sha256,
        summary=(
            f"Constructed eligible MarketContext ({context.context_status.value}) "
            f"with {len(chain_universe.entries)} chain quotes."
        ),
        warnings=_dedupe_texts(context.eligibility.model_evidence_notes, limit=16),
    )

    # Stage 3: Candidate Generation
    gen_res = _run_stage(
        PipelineStageName.CANDIDATE_GENERATION,
        lambda: generate_strategy_candidates(
            context,
            chain_universe,
            generation_config=cfg.generation_config,
            fee_registry=request.fee_registry,
            margin_registry=request.margin_registry,
        ),
    )
    if not cfg.allow_partial_results and gen_res.was_truncated_by_resource_limit:
        raise StrategyResourceLimitError(
            gen_res.resource_limit_reason
            or "Candidate generation truncated by resource limit with allow_partial_results=False."
        )
    gen_warns: list[str] = []
    if gen_res.was_truncated_by_resource_limit and gen_res.resource_limit_reason is not None:
        gen_warns.append(gen_res.resource_limit_reason)
    gen_status = (
        PipelineStageStatus.PARTIAL
        if gen_res.was_truncated_by_resource_limit
        else (
            PipelineStageStatus.COMPLETED_WITH_WARNINGS
            if gen_res.rejections
            else PipelineStageStatus.COMPLETED
        )
    )
    stage_records[PipelineStageName.CANDIDATE_GENERATION] = StrategyPipelineStageRecord(
        stage=PipelineStageName.CANDIDATE_GENERATION,
        status=gen_status,
        artifact_id=gen_res.generation_id,
        artifact_checksum_sha256=gen_res.result_checksum_sha256,
        summary=(
            f"Generated {gen_res.generated_candidate_count} candidate(s) and "
            f"{gen_res.rejection_count} rejection(s) across "
            f"{gen_res.combinations_examined} examined combinations."
        ),
        warnings=tuple(gen_warns),
    )
    warnings.extend(gen_warns)

    # Stage 4: Quantitative Evaluation
    eval_batch: StrategyEvaluationBatchResult | None = None
    if gen_res.generated_candidate_count == 0:
        stage_records[PipelineStageName.QUANTITATIVE_EVALUATION] = StrategyPipelineStageRecord(
            stage=PipelineStageName.QUANTITATIVE_EVALUATION,
            status=PipelineStageStatus.SKIPPED,
            summary="Skipped quantitative evaluation because zero candidates were generated.",
        )
    else:
        eval_batch = _run_stage(
            PipelineStageName.QUANTITATIVE_EVALUATION,
            lambda: evaluate_strategy_candidates(
                gen_res,
                context,
                chain_universe,
                evaluation_config=cfg.evaluation_config,
                fee_registry=request.fee_registry,
                historical_bars=request.historical_bars,
                calendar=request.calendar,
            ),
        )
        unavail_stage4_codes = {
            RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE,
            RejectionReasonCode.INVALID_MARKET_CONTEXT,
            RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE,
            RejectionReasonCode.MISSING_CONTRACT_SPECIFICATION,
            RejectionReasonCode.RESOURCE_LIMIT_REACHED,
            RejectionReasonCode.MISSING_REQUIRED_RISK_DATA,
        }
        all_phys_unavail = eval_batch.evaluated_count > 0 and all(
            ev.physical_status == EvaluationMetricStatus.UNAVAILABLE for ev in eval_batch.evaluated
        )
        some_phys_unavail = any(
            ev.physical_status == EvaluationMetricStatus.UNAVAILABLE
            or ev.evaluation_status in (EvaluationStatus.FAILED, EvaluationStatus.REJECTED)
            for ev in eval_batch.evaluated
        )
        some_failed_eval = eval_batch.evaluated_count < gen_res.generated_candidate_count
        has_eval_warns = any(
            ev.warnings or ev.physical_status == EvaluationMetricStatus.DEGRADED_PROXY
            for ev in eval_batch.evaluated
        )
        gen_rej_sigs = {(r.candidate_id, r.reason_code, r.detail) for r in gen_res.rejections}
        stage4_rejs = [
            r
            for r in eval_batch.rejections
            if (r.candidate_id, r.reason_code, r.detail) not in gen_rej_sigs
        ]
        if all_phys_unavail or (
            eval_batch.evaluated_count == 0
            and any(r.reason_code in unavail_stage4_codes for r in stage4_rejs)
        ):
            eval_status = PipelineStageStatus.UNAVAILABLE
        elif eval_batch.evaluated_count == 0:
            eval_status = PipelineStageStatus.COMPLETED_WITH_WARNINGS
        elif some_failed_eval or some_phys_unavail:
            eval_status = PipelineStageStatus.PARTIAL
        elif has_eval_warns:
            eval_status = PipelineStageStatus.COMPLETED_WITH_WARNINGS
        else:
            eval_status = PipelineStageStatus.COMPLETED

        if not cfg.allow_partial_results and eval_status in (
            PipelineStageStatus.PARTIAL,
            PipelineStageStatus.UNAVAILABLE,
        ):
            raise StrategyEvaluationError(
                "Quantitative evaluation incomplete or unavailable while "
                "allow_partial_results=False."
            )

        eval_warns = _dedupe_texts(
            [w for ev in eval_batch.evaluated for w in ev.warnings], limit=16
        )
        stage_records[PipelineStageName.QUANTITATIVE_EVALUATION] = StrategyPipelineStageRecord(
            stage=PipelineStageName.QUANTITATIVE_EVALUATION,
            status=eval_status,
            artifact_id=eval_batch.batch_id,
            artifact_checksum_sha256=eval_batch.batch_checksum_sha256,
            summary=(
                f"Evaluated {eval_batch.evaluated_count}/{gen_res.generated_candidate_count} "
                f"candidate(s) ({eval_batch.rejection_count} total rejections)."
            ),
            warnings=eval_warns,
        )
        warnings.extend(eval_warns)

    # Stage 5: Portfolio Overlay
    if request.portfolio is None and (
        cfg.portfolio_config.require_portfolio_assessment
        or cfg.ranking_config.require_portfolio_assessment
    ):
        raise StrategyPortfolioError(
            "Portfolio assessment is required by configuration, but request.portfolio is None."
        )

    port_batch: PortfolioImpactBatchResult | None = None
    if eval_batch is None or eval_batch.evaluated_count == 0:
        stage_records[PipelineStageName.PORTFOLIO_OVERLAY] = StrategyPipelineStageRecord(
            stage=PipelineStageName.PORTFOLIO_OVERLAY,
            status=PipelineStageStatus.SKIPPED,
            summary="Skipped portfolio overlay because zero evaluated candidates exist.",
        )
    else:
        cand_map = {c.candidate_id: c for c in gen_res.candidates}
        eval_cands = [cand_map[ev.candidate_id] for ev in eval_batch.evaluated]
        effective_margin = (
            request.portfolio_margin_schedule
            if request.portfolio_margin_schedule is not None
            else request.margin_registry
        )
        port_batch = _run_stage(
            PipelineStageName.PORTFOLIO_OVERLAY,
            lambda: assess_portfolio_compatibility_batch(
                eval_cands,
                eval_batch.evaluated,
                portfolio=request.portfolio,
                portfolio_market_snapshot=request.portfolio_market_snapshot,
                overlay_config=cfg.portfolio_config,
                aligned_returns=request.aligned_returns,
                covariance_spec=request.covariance_spec,
                historical_var_config=request.historical_var_config,
                parametric_var_config=request.parametric_var_config,
                monte_carlo_config=request.monte_carlo_config,
                stress_scenarios=request.stress_scenarios,
                margin_schedule=effective_margin,
                contract_tenor_buckets=request.contract_tenor_buckets,
                market_context=context,
                candidate_assets=request.candidate_assets,
                operating_mode=cfg.operating_mode,
            ),
        )
        port_warns = list(
            _dedupe_texts([w for a in port_batch.assessments for w in a.warnings], limit=16)
        )
        unavail_limit_names = sorted(
            {chk for a in port_batch.assessments for chk in a.unavailable_checks}
        )
        if request.portfolio is None:
            if not cfg.allow_partial_results:
                raise StrategyPortfolioError(
                    "Portfolio compatibility unassessed (portfolio=None) while "
                    "allow_partial_results=False."
                )
            port_status = PipelineStageStatus.UNAVAILABLE
            port_summary = (
                "No portfolio supplied; compatibility marked NOT_ASSESSED_NO_PORTFOLIO "
                f"across {port_batch.assessed_count} candidate(s)."
            )
        elif unavail_limit_names:
            unavail_msg = (
                "Portfolio overlay checks unavailable: " + ", ".join(unavail_limit_names) + "."
            )
            if not cfg.allow_partial_results:
                raise StrategyPortfolioError(f"{unavail_msg} (allow_partial_results=False)")
            port_warns.append(unavail_msg)
            port_status = PipelineStageStatus.PARTIAL
            port_summary = (
                f"Assessed {port_batch.assessed_count} candidate(s) with unavailable checks "
                f"({len(unavail_limit_names)} check type(s)); blocked={port_batch.blocked_count}."
            )
        elif port_batch.blocked_count > 0 or port_warns:
            port_status = PipelineStageStatus.COMPLETED_WITH_WARNINGS
            port_summary = (
                f"Assessed {port_batch.assessed_count} candidate(s) against portfolio "
                f"({port_batch.blocked_count} blocked)."
            )
        else:
            port_status = PipelineStageStatus.COMPLETED
            port_summary = (
                f"Assessed {port_batch.assessed_count} candidate(s) against portfolio (0 blocked)."
            )
        dedup_port_warns = _dedupe_texts(port_warns, limit=16)
        stage_records[PipelineStageName.PORTFOLIO_OVERLAY] = StrategyPipelineStageRecord(
            stage=PipelineStageName.PORTFOLIO_OVERLAY,
            status=port_status,
            artifact_id=port_batch.batch_id,
            artifact_checksum_sha256=port_batch.batch_checksum_sha256,
            summary=port_summary,
            warnings=dedup_port_warns,
        )
        warnings.extend(dedup_port_warns)

    # Stage 6: Ranking and Selection
    if eval_batch is None:
        ranking_res = _run_stage(
            PipelineStageName.RANKING_AND_SELECTION,
            lambda: rank_and_select_strategies(
                context,
                (),
                (),
                ranking_config=cfg.ranking_config,
                portfolio_assessments=port_batch,
                prior_rejections=gen_res.rejections,
            ),
        )
    elif eval_batch.evaluated_count == 0:
        # All generated candidates failed evaluation; preserve Stage 4 failures without
        # duplicating MISSING_REQUIRED_RISK_DATA records on already-rejected candidates.
        ranking_res = _run_stage(
            PipelineStageName.RANKING_AND_SELECTION,
            lambda: rank_and_select_strategies(
                context,
                (),
                (),
                ranking_config=cfg.ranking_config,
                portfolio_assessments=port_batch,
                prior_rejections=eval_batch.rejections,
            ),
        )
    else:
        cand_map_r = {c.candidate_id: c for c in gen_res.candidates}
        eval_cands_r = tuple(cand_map_r[ev.candidate_id] for ev in eval_batch.evaluated)
        ranking_res = _run_stage(
            PipelineStageName.RANKING_AND_SELECTION,
            lambda: rank_and_select_strategies(
                context,
                eval_cands_r,
                eval_batch.evaluated,
                ranking_config=cfg.ranking_config,
                portfolio_assessments=port_batch,
                prior_rejections=eval_batch.rejections,
            ),
        )
    assumptions.extend(ranking_res.assumptions_notes)
    warnings.extend(ranking_res.warnings)

    rank_status = (
        PipelineStageStatus.COMPLETED_WITH_WARNINGS
        if (ranking_res.selected_count == 0 or ranking_res.is_provisional or ranking_res.warnings)
        else PipelineStageStatus.COMPLETED
    )
    stage_records[PipelineStageName.RANKING_AND_SELECTION] = StrategyPipelineStageRecord(
        stage=PipelineStageName.RANKING_AND_SELECTION,
        status=rank_status,
        artifact_id=ranking_res.ranking_id,
        artifact_checksum_sha256=ranking_res.result_checksum_sha256,
        summary=(
            f"Ranked {ranking_res.eligible_count}/{ranking_res.total_candidates_input} eligible "
            f"candidate(s); selected={ranking_res.selected_count}, "
            f"alternatives={len(ranking_res.alternatives)}, "
            f"calibration={ranking_res.calibration_availability.value}."
        ),
        warnings=_dedupe_texts(ranking_res.warnings, limit=16),
    )

    # Stage 7: Explanation
    expl_report = _run_stage(
        PipelineStageName.EXPLANATION,
        lambda: explain_ranking_and_selection(
            ranking_res,
            context=context,
            config=cfg.explanation_config,
        ),
    )
    assumptions.extend(expl_report.system_assumptions_and_limitations)
    warnings.extend(expl_report.epistemic_warnings)

    if expl_report.overall_completeness == ExplanationCompletenessStatus.COMPLETE:
        expl_status = PipelineStageStatus.COMPLETED
    elif (
        expl_report.overall_completeness
        == ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
    ):
        expl_status = PipelineStageStatus.PARTIAL
    else:
        expl_status = PipelineStageStatus.FAILED

    if (
        not cfg.allow_partial_results
        and (expl_status == PipelineStageStatus.FAILED or ranking_res.selected_count > 0)
        and expl_status != PipelineStageStatus.COMPLETED
    ):
        raise StrategyEngineError(
            f"Explanation report completeness '{expl_report.overall_completeness.value}' "
            "is not COMPLETE while allow_partial_results=False."
        )

    stage_records[PipelineStageName.EXPLANATION] = StrategyPipelineStageRecord(
        stage=PipelineStageName.EXPLANATION,
        status=expl_status,
        artifact_id=expl_report.report_id,
        artifact_checksum_sha256=expl_report.report_checksum_sha256,
        summary=(
            f"Generated explanation report (completeness={expl_report.overall_completeness.value}, "
            f"selected={len(expl_report.selected_explanations)}, "
            f"rejections={len(expl_report.rejection_explanations)})."
        ),
        warnings=_dedupe_texts(expl_report.epistemic_warnings, limit=16),
    )

    # Stage 8: Empirical Validation Assessment
    data_avail, val_rep, stage8_rec, stage8_warns = _assess_stage8_validation(
        request=request,
        context=context,
        gen_res=gen_res,
        eval_batch=eval_batch,
        port_batch=port_batch,
        ranking_res=ranking_res,
        expl_report=expl_report,
    )
    stage_records[PipelineStageName.EMPIRICAL_VALIDATION] = stage8_rec
    warnings.extend(stage8_warns)

    all_rejs = [*ranking_res.rejections, *ranking_res.prior_rejections]

    if ranking_res.selected_count == 0:
        if (
            gen_res.generated_candidate_count > 0
            and stage_records[PipelineStageName.QUANTITATIVE_EVALUATION].status
            == PipelineStageStatus.UNAVAILABLE
        ):
            outcome = PipelineOutcomeStatus.FAILED_UPSTREAM_UNAVAILABLE
            is_partial = False
        else:
            outcome = PipelineOutcomeStatus.NO_ELIGIBLE_CANDIDATES
            is_partial = gen_res.was_truncated_by_resource_limit
    else:
        rec_stages_partial = any(
            stage_records[st].status
            in (
                PipelineStageStatus.PARTIAL,
                PipelineStageStatus.UNAVAILABLE,
                PipelineStageStatus.FAILED,
                PipelineStageStatus.BLOCKED,
            )
            for st in (
                PipelineStageName.CANDIDATE_GENERATION,
                PipelineStageName.QUANTITATIVE_EVALUATION,
                PipelineStageName.PORTFOLIO_OVERLAY,
                PipelineStageName.RANKING_AND_SELECTION,
                PipelineStageName.EXPLANATION,
            )
        )
        if rec_stages_partial:
            outcome = PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED
            is_partial = True
        else:
            outcome = PipelineOutcomeStatus.RECOMMENDATIONS_PRODUCED
            is_partial = False

    return _finalize_result(
        request=request,
        outcome_status=outcome,
        is_partial=is_partial,
        market_context=context,
        chain_universe=chain_universe,
        gen_res=gen_res,
        eval_batch=eval_batch,
        port_batch=port_batch,
        ranking_res=ranking_res,
        expl_report=expl_report,
        data_availability=data_avail,
        validation_report=val_rep,
        stage_records=stage_records,
        rejections=all_rejs,
        assumptions=assumptions,
        warnings=warnings,
    )


def generate_strategy_recommendations(
    underlying_quote: UnderlyingQuote | HistoricalUnderlyingObservation,
    option_chain: OptionChainSnapshot | HistoricalOptionChainSnapshot | None,
    *,
    as_of_utc: datetime,
    risk_free_rate: Decimal | int | str,
    engine_config: StrategyEngineConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    margin_registry: VersionedMarginScheduleRegistry,
    request_id: str | None = None,
    underlying_asset: UnderlyingAsset | None = None,
    market_data_origin: DataOrigin | None = None,
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None = None,
    option_contracts: Mapping[str, OptionContract] | None = None,
    historical_contracts: Mapping[str, HistoricalOptionContract] | None = None,
    settlement_types_by_contract: Mapping[str, SettlementType] | None = None,
    regime_result: RegimeInferenceResult | None = None,
    forecast_outputs: Sequence[CalibratedForecastOutput] | None = None,
    model_versions: Mapping[str, ModelVersionRecord] | None = None,
    validation_reports: Mapping[str, ComprehensiveWalkForwardReport] | None = None,
    monitoring_reports: Mapping[str, MonitoringReport] | None = None,
    instrument_registry: InstrumentRegistry | None = None,
    portfolio: Portfolio | None = None,
    portfolio_market_snapshot: PortfolioMarketSnapshot | None = None,
    aligned_returns: AlignedFactorReturns | None = None,
    covariance_spec: CovarianceMatrixSpec | None = None,
    historical_var_config: PortfolioHistoricalVarConfig | None = None,
    parametric_var_config: PortfolioParametricVarConfig | None = None,
    monte_carlo_config: PortfolioMonteCarloConfig | None = None,
    stress_scenarios: StressScenarioSet | Sequence[PortfolioStressScenario] | None = None,
    portfolio_margin_schedule: MarginScheduleConfig | VersionedMarginScheduleRegistry | None = None,
    contract_tenor_buckets: Mapping[str, str] | None = None,
    candidate_assets: Mapping[str, UnderlyingAsset] | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
    context_id: str | None = None,
    validation_request: StrategyValidationRequest | None = None,
    historical_repository: HistoricalRepository | None = None,
    raw_risk_series: AlignedRiskSeries | None = None,
    causal_view: CausalDataView | None = None,
) -> StrategyPipelineResult:
    """Convenience entry point wrapping StrategyPipelineRequest + run_strategy_pipeline."""
    request = StrategyPipelineRequest(
        request_id=request_id,
        as_of_utc=as_of_utc,
        risk_free_rate=risk_free_rate,  # type: ignore[arg-type]
        engine_config=engine_config,
        fee_registry=fee_registry,
        margin_registry=margin_registry,
        underlying_quote=underlying_quote,
        option_chain=option_chain,
        underlying_asset=underlying_asset,
        market_data_origin=market_data_origin,
        historical_bars=historical_bars,
        option_contracts=option_contracts,
        historical_contracts=historical_contracts,
        settlement_types_by_contract=settlement_types_by_contract,
        regime_result=regime_result,
        forecast_outputs=forecast_outputs,
        model_versions=model_versions,
        validation_reports=validation_reports,
        monitoring_reports=monitoring_reports,
        instrument_registry=instrument_registry,
        calendar=calendar,
        context_id=context_id,
        portfolio=portfolio,
        portfolio_market_snapshot=portfolio_market_snapshot,
        aligned_returns=aligned_returns,
        covariance_spec=covariance_spec,
        historical_var_config=historical_var_config,
        parametric_var_config=parametric_var_config,
        monte_carlo_config=monte_carlo_config,
        stress_scenarios=stress_scenarios,
        portfolio_margin_schedule=portfolio_margin_schedule,
        contract_tenor_buckets=contract_tenor_buckets,
        candidate_assets=candidate_assets,
        validation_request=validation_request,
        historical_repository=historical_repository,
        raw_risk_series=raw_risk_series,
        causal_view=causal_view,
    )
    return run_strategy_pipeline(request)

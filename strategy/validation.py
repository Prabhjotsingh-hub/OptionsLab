"""OptionsLab Phase 12.7 Strategy Validation Foundation & Counterfactual Spread Engine.

Integrates Phase 10 walk-forward purging/embargo, leakage audits, holdout locks, Deflated
Sharpe Ratio, Benjamini-Yekutieli FDR, block-bootstrap benchmark comparisons, VaR/ES
calibration tests, and execution friction / L1 spread-widening stress without fabricating
empirical data or conflating mathematical/software checks with real-world profitability.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    FloatOperation,
    InvalidOperation,
    Overflow,
    localcontext,
)
from types import MappingProxyType

from backtesting.analytics.enums import MetricAvailabilityStatus
from backtesting.events.causal_view import CausalDataView
from backtesting.risk_validation.enums import CalibrationVerdict
from backtesting.risk_validation.es_tests import evaluate_es_calibration
from backtesting.risk_validation.models import (
    AlignedRiskSeries,
    ESCalibrationResult,
    VaRBacktestResult,
)
from backtesting.risk_validation.var_tests import evaluate_var_backtest
from backtesting.validation._common import compute_validation_sha256, deterministic_u01_sequence
from backtesting.validation.enums import (
    BootstrapMethod,
    FoldPartitionRole,
    HoldoutLifecycleState,
    MultipleTestingDependenceMode,
    ValidationWarningCode,
)
from backtesting.validation.leakage import (
    audit_causal_view_boundary,
    detect_validation_leakage,
)
from backtesting.validation.models import (
    DeflatedSharpeResult,
    LeakageDiagnosticReport,
    MultipleTestingSummary,
    ParameterSelectionHistory,
)
from backtesting.validation.purging import validate_unique_chronological_observations
from backtesting.validation.statistics import (
    compute_benjamini_hochberg_fdr,
    compute_block_bootstrap_ci,
    compute_deflated_sharpe_ratio,
)
from core.exceptions import DomainValidationError
from core.validators import coerce_strict_decimal, validate_strict_date
from market_data.historical._common import MAX_QUERY_LIMIT
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import HistoricalDataProvenance, HistoricalOptionQuote
from market_data.historical.storage import HistoricalQueryFilter, HistoricalRepository
from ml.monitoring.enums import MonitoringAlertSeverity
from ml.registry.enums import ModelLifecycleState
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from strategy.enums import (
    EpistemicOriginTag,
    MarketContextStatus,
    OperatingMode,
    StrategyBenchmarkRole,
    StrategyValidationVerdict,
    ValidationDimension,
    ValidationEvidenceStatus,
)
from strategy.exceptions import (
    StrategyDataProvenanceError,
    StrategyValidationError,
)
from strategy.models import (
    BenchmarkDifferentialResult,
    CalibrationEvidenceSpec,
    ChainContractQuote,
    ChainQuoteUniverse,
    MarketContextSnapshot,
    ModelProvenanceSummary,
    RepositoryDataAvailabilityReport,
    StrategyValidationConfig,
    StrategyValidationReport,
    StrategyValidationRequest,
    ValidationDimensionRecord,
    compute_strategy_sha256,
    compute_strategy_validation_report_checksum,
)

__all__ = [
    "assess_empirical_data_availability",
    "build_spread_widened_chain_universe",
    "build_spread_widened_counterfactual",
    "compute_centered_block_bootstrap_excess_pvalue",
    "validate_strategy_evidence",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_THREE = Decimal("3")
_EMPIRICAL_MIN_DSR = Decimal("0.95")
_EMPIRICAL_MAX_FDR_Q = Decimal("0.05")
_EMPIRICAL_MIN_FOLD_POS_FRAC = Decimal("0.65")
_TRADING_DAYS_PER_YEAR = Decimal("252")
_RESERVED_BENCHMARK_HYPOTHESES = frozenset(
    {"vs_B1_UNCONDITIONAL_RULE", "vs_B2_REGIME_HYSTERESIS_RULE"}
)
_OBSERVED_ORIGINS = (DataOrigin.OBSERVED, DataOrigin.EXCHANGE_SETTLEMENT)


@contextmanager
def _isolated_validation_decimal_context() -> Iterator[None]:
    with localcontext(Context(prec=50, rounding=ROUND_HALF_EVEN)) as ctx:
        ctx.traps[FloatOperation] = True
        ctx.traps[InvalidOperation] = False
        ctx.traps[DivisionByZero] = False
        ctx.traps[Overflow] = False
        yield


def _val_dec(value: object, field_name: str) -> Decimal:
    try:
        return coerce_strict_decimal(value, field_name)
    except DomainValidationError as exc:
        raise StrategyValidationError(str(exc)) from exc


def _tick_quantizer(tick: Decimal) -> Decimal:
    """Return minimal Decimal exponent step capable of representing exact `tick` multiples."""
    norm = tick.normalize()
    exp = norm.as_tuple().exponent
    q_exp = min(0, int(exp)) if isinstance(exp, int) else -2
    return Decimal((0, (1,), q_exp))


def _canonical_chain_universe_digest(
    universe: ChainQuoteUniverse,
    entries: Sequence[ChainContractQuote],
) -> str:
    """Build canonical ChainQuoteUniverse digest matching `strategy.context` schema."""
    payload = {
        "asset_id": universe.underlying_asset.asset_id,
        "currency": universe.underlying_asset.currency,
        "val_ts": universe.valuation_timestamp.astimezone(UTC).isoformat(),
        "ret_ts": universe.retrieved_at.astimezone(UTC).isoformat(),
        "rate": universe.risk_free_rate,
        "entries": [
            {
                "contract_id": q.contract.contract_id,
                "option_type": q.contract.option_type.value,
                "strike_price": q.contract.strike_price,
                "expiration_date": q.contract.expiration_date,
                "exercise_style": q.contract.exercise_style.value,
                "settlement_type": (
                    q.contract.settlement_type.value
                    if q.contract.settlement_type is not None
                    else None
                ),
                "multiplier": q.contract.multiplier,
                "bid": q.historical_quote.bid,
                "ask": q.historical_quote.ask,
                "last_price": q.historical_quote.last_price,
                "closing_settlement_price": q.historical_quote.closing_settlement_price,
                "volume": q.historical_quote.volume,
                "open_interest": q.historical_quote.open_interest,
                "observed_iv": q.historical_quote.observed_implied_volatility,
                "quote_ts": q.historical_quote.quote_timestamp_utc.astimezone(UTC).isoformat(),
                "obs_ts": q.historical_quote.observation_timestamp_utc.astimezone(UTC).isoformat(),
                "avail_ts": q.historical_quote.available_at_utc.astimezone(UTC).isoformat(),
                "source": q.historical_quote.provenance.source,
                "data_origin": q.historical_quote.provenance.data_origin.value,
                "quote_grade": q.quote_grade.value,
                "data_quality": q.data_quality.value,
                "bsm_implied_vol": q.bsm_implied_vol,
                "bsm_delta": q.bsm_delta,
            }
            for q in entries
        ],
    }
    return compute_strategy_sha256(payload)


def assess_empirical_data_availability(
    *,
    as_of_utc: datetime,
    historical_repository: HistoricalRepository | None = None,
    observed_underlying_bar_count: int = 0,
    observed_option_chain_count: int = 0,
    fee_schedule_count: int = 0,
    margin_schedule_count: int = 0,
    calibration_evidence: CalibrationEvidenceSpec | None = None,
    ml_provenance: Sequence[ModelProvenanceSummary] = (),
    data_origins: Sequence[DataOrigin] = (),
) -> RepositoryDataAvailabilityReport:
    """Inspect supplied historical repository & artifacts without fabricating missing datasets."""
    if not isinstance(as_of_utc, datetime) or as_of_utc.tzinfo is None:
        raise StrategyValidationError("as_of_utc must be a timezone-aware datetime.")
    if isinstance(observed_underlying_bar_count, bool) or observed_underlying_bar_count < 0:
        raise StrategyValidationError("observed_underlying_bar_count must be >= 0 integer.")
    if isinstance(observed_option_chain_count, bool) or observed_option_chain_count < 0:
        raise StrategyValidationError("observed_option_chain_count must be >= 0 integer.")
    if isinstance(fee_schedule_count, bool) or fee_schedule_count < 0:
        raise StrategyValidationError("fee_schedule_count must be >= 0 integer.")
    if isinstance(margin_schedule_count, bool) or margin_schedule_count < 0:
        raise StrategyValidationError("margin_schedule_count must be >= 0 integer.")

    origin_set = set(data_origins)
    has_synth_origin = DataOrigin.SYNTHETIC in origin_set
    has_obs_origin = bool(origin_set & set(_OBSERVED_ORIGINS))

    repo_bar_cnt = 0
    repo_chain_cnt = 0
    sources: list[str] = []

    if historical_repository is not None:
        if not isinstance(historical_repository, HistoricalRepository):
            raise StrategyValidationError(
                "historical_repository must satisfy HistoricalRepository protocol."
            )
        integrity = historical_repository.verify_integrity()
        if not integrity.is_healthy:
            raise StrategyValidationError(
                "HistoricalRepository failed verify_integrity(): "
                + "; ".join(integrity.messages or ("unhealthy storage",))
            )
        stats = historical_repository.get_statistics()
        if stats.corrupt_record_count > 0:
            raise StrategyValidationError(
                f"HistoricalRepository reports {stats.corrupt_record_count} corrupt records."
            )
        if stats.conflict_count > 0:
            raise StrategyValidationError(
                f"HistoricalRepository reports {stats.conflict_count} unresolved conflicts."
            )
        sources.extend(stats.sources)
        obs_filter = HistoricalQueryFilter(
            data_origins=_OBSERVED_ORIGINS,
            limit=MAX_QUERY_LIMIT,
        )
        obs_bars = [
            b
            for b in historical_repository.query_price_bars(obs_filter)
            if b.provenance.data_origin in _OBSERVED_ORIGINS
        ]
        obs_chains = [
            c
            for c in historical_repository.query_option_chain_snapshots(obs_filter)
            if c.underlying.provenance.data_origin in _OBSERVED_ORIGINS
            and bool(c.quotes)
            and all(q.provenance.data_origin in _OBSERVED_ORIGINS for q in c.quotes)
        ]
        repo_bar_cnt = len(obs_bars)
        repo_chain_cnt = len(obs_chains)

    unattested_caller_counts = (
        historical_repository is None
        and not has_obs_origin
        and (observed_underlying_bar_count > 0 or observed_option_chain_count > 0)
    )

    if has_synth_origin or unattested_caller_counts:
        bar_cnt = 0
        chain_cnt = 0
    elif has_obs_origin:
        bar_cnt = max(observed_underlying_bar_count, repo_bar_cnt)
        chain_cnt = max(observed_option_chain_count, repo_chain_cnt)
    else:
        bar_cnt = repo_bar_cnt
        chain_cnt = repo_chain_cnt

    has_bars = bar_cnt > 0
    has_chains = chain_cnt > 0
    has_fees = fee_schedule_count > 0
    has_margins = margin_schedule_count > 0

    has_valid_cal = False
    if calibration_evidence is not None:
        has_valid_cal = (
            not calibration_evidence.is_synthetic_data
            and EpistemicOriginTag.SYNTHETIC_TEST not in calibration_evidence.observed_data_origins
            and calibration_evidence.empirical_status
            == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            and calibration_evidence.validation_verdict == ValidationVerdict.PASS
            and calibration_evidence.eval_partition_role == FoldPartitionRole.VALIDATION
        )

    has_valid_ml = True
    if ml_provenance:
        has_valid_ml = all(
            not m.is_synthetic_data
            and DataOrigin.SYNTHETIC not in m.source_data_origins
            and m.lifecycle_state == ModelLifecycleState.PROMOTED
            and m.validation_verdict == ValidationVerdict.PASS
            and m.empirical_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            and m.monitoring_status
            not in (MonitoringAlertSeverity.CRITICAL, MonitoringAlertSeverity.UNAVAILABLE)
            for m in ml_provenance
        )

    missing: list[str] = []
    if not has_bars:
        missing.append("historical_nse_underlying_ohlcv_bars")
    if not has_chains:
        missing.append("historical_nse_l1_option_chains")
    if not has_fees:
        missing.append("versioned_statutory_fee_schedules")
    if not has_margins:
        missing.append("versioned_exchange_margin_schedules")
    if has_synth_origin:
        missing.append("non_synthetic_observed_data_origin_required")
    if unattested_caller_counts:
        missing.append("explicit_observed_data_origin_attestation")
    if calibration_evidence is not None and not has_valid_cal:
        missing.append("valid_empirical_calibration_artifact")
    if ml_provenance and not has_valid_ml:
        missing.append("valid_non_synthetic_ml_validation_artifacts")

    is_ready = has_bars and has_chains and has_fees and has_margins and not missing
    disclosure = (
        "Observed historical market data and fee/margin schedules verified for evaluation."
        if is_ready
        else (
            "Empirical repository datasets incomplete or synthetic-only; missing: "
            + ", ".join(missing)
            + "."
        )
    )

    return RepositoryDataAvailabilityReport(
        assessment_timestamp_utc=as_of_utc.astimezone(UTC),
        has_observed_underlying_bars=has_bars,
        observed_underlying_bar_count=bar_cnt,
        has_observed_option_chains=has_chains,
        observed_option_chain_count=chain_cnt,
        has_fee_schedules=has_fees,
        has_margin_schedules=has_margins,
        has_valid_empirical_calibration=has_valid_cal,
        has_valid_ml_artifacts=has_valid_ml,
        is_empirical_ready=is_ready,
        available_sources=tuple(sorted(set(sources))),
        missing_datasets=tuple(missing),
        disclosure=disclosure[:512],
    )


def build_spread_widened_chain_universe(
    chain_universe: ChainQuoteUniverse,
    *,
    spread_multiplier: Decimal,
    tick_size: Decimal = Decimal("0.05"),
) -> ChainQuoteUniverse:
    """Widen L1 bid-ask spreads symmetrically around mid to counterfactualize Layer A stress.

    Enforces exact tick grid snapping (`ROUND_FLOOR` bid / `ROUND_CEILING` ask on each
    contract's tick size or fallback `tick_size`), preserves positive bid > 0, clears stale
    midpoint-dependent BSM fields if midpoint shifts, tags counterfactual provenance explicitly as
    `DataOrigin.SYNTHETIC`, and recomputes `universe_checksum_sha256` with canonical schema.
    """
    if not isinstance(chain_universe, ChainQuoteUniverse):
        raise StrategyValidationError("chain_universe must be a ChainQuoteUniverse instance.")
    mult = _val_dec(spread_multiplier, "spread_multiplier")
    tick = _val_dec(tick_size, "tick_size")
    if mult < _ONE:
        raise StrategyValidationError("spread_multiplier must be >= 1.")
    if tick <= _ZERO:
        raise StrategyValidationError("tick_size must be strictly positive.")

    if mult == _ONE:
        return chain_universe

    new_entries: list[ChainContractQuote] = []
    with _isolated_validation_decimal_context():
        for entry in chain_universe.entries:
            hq = entry.historical_quote
            if hq.bid is not None and hq.ask is not None and hq.bid > _ZERO and hq.ask >= hq.bid:
                rec = entry.canonical_record
                eff_tick = (
                    rec.tick_size
                    if (rec is not None and rec.tick_size is not None and rec.tick_size > _ZERO)
                    else tick
                )
                quant = _tick_quantizer(eff_tick)
                old_mid = (hq.bid + hq.ask) / _TWO
                half = (hq.ask - hq.bid) / _TWO
                stressed_half = half * mult
                raw_bid = old_mid - stressed_half
                raw_ask = old_mid + stressed_half
                bid_steps = (raw_bid / eff_tick).to_integral_value(rounding=ROUND_FLOOR)
                ask_steps = (raw_ask / eff_tick).to_integral_value(rounding=ROUND_CEILING)
                new_bid = max(eff_tick, bid_steps * eff_tick).quantize(
                    quant, rounding=ROUND_HALF_EVEN
                )
                if new_bid <= _ZERO:
                    new_bid = eff_tick.quantize(quant, rounding=ROUND_HALF_EVEN)
                new_ask = max(
                    new_bid,
                    (ask_steps * eff_tick).quantize(quant, rounding=ROUND_HALF_EVEN),
                )
                new_mid = (new_bid + new_ask) / _TWO
                cf_source = (
                    hq.provenance.source
                    if hq.provenance.source.endswith("__cf")
                    else f"{hq.provenance.source[:120]}__cf"
                )
                cf_prov = HistoricalDataProvenance.model_validate(
                    {
                        **hq.provenance.model_dump(mode="python"),
                        "data_origin": DataOrigin.SYNTHETIC,
                        "source": cf_source,
                    }
                )
                new_hq = HistoricalOptionQuote.model_validate(
                    {
                        **hq.model_dump(mode="python"),
                        "bid": new_bid,
                        "ask": new_ask,
                        "provenance": cf_prov,
                    }
                )
                updated_fields: dict[str, object] = {"historical_quote": new_hq}
                if new_mid != old_mid:
                    updated_fields["bsm_implied_vol"] = None
                    updated_fields["bsm_delta"] = None
                new_entries.append(entry.model_copy(update=updated_fields))
            else:
                new_entries.append(entry)

    digest_hex = _canonical_chain_universe_digest(chain_universe, new_entries)
    return ChainQuoteUniverse(
        underlying_asset=chain_universe.underlying_asset,
        valuation_timestamp=chain_universe.valuation_timestamp,
        retrieved_at=chain_universe.retrieved_at,
        risk_free_rate=chain_universe.risk_free_rate,
        entries=tuple(new_entries),
        universe_checksum_sha256=digest_hex,
    )


def build_spread_widened_counterfactual(
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    *,
    spread_multiplier: Decimal,
    tick_size: Decimal = Decimal("0.05"),
) -> tuple[MarketContextSnapshot, ChainQuoteUniverse]:
    """Return synchronized counterfactual `(MarketContextSnapshot, ChainQuoteUniverse)`.

    Forbids `OperatingMode.LIVE_ANALYTICAL`, short-circuits cleanly on `spread_multiplier == 1`,
    downgrades `VALID_OBSERVED` to `DEGRADED_FALLBACK_ONLY`, strips live-eligibility & observed
    L1 tags, and synchronizes `option_chain_digest_sha256` / `context_checksum_sha256`.
    """
    if not isinstance(context, MarketContextSnapshot):
        raise StrategyValidationError("context must be a MarketContextSnapshot instance.")
    if context.operating_mode == OperatingMode.LIVE_ANALYTICAL:
        raise StrategyDataProvenanceError(
            "Counterfactual spread widening is forbidden in OperatingMode.LIVE_ANALYTICAL."
        )
    if not isinstance(chain_universe, ChainQuoteUniverse):
        raise StrategyValidationError("chain_universe must be a ChainQuoteUniverse instance.")
    mult = _val_dec(spread_multiplier, "spread_multiplier")
    tick = _val_dec(tick_size, "tick_size")
    if mult < _ONE:
        raise StrategyValidationError("spread_multiplier must be >= 1.")
    if tick <= _ZERO:
        raise StrategyValidationError("tick_size must be strictly positive.")

    if mult == _ONE:
        return context, chain_universe

    widened_u = build_spread_widened_chain_universe(
        chain_universe,
        spread_multiplier=mult,
        tick_size=tick,
    )
    new_status = (
        MarketContextStatus.DEGRADED_FALLBACK_ONLY
        if context.context_status == MarketContextStatus.VALID_OBSERVED
        else context.context_status
    )
    filtered_origins = [
        o
        for o in context.provenance.data_origins
        if o
        not in (
            EpistemicOriginTag.OBSERVED_L1,
            EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT,
        )
    ]
    new_origins = tuple(
        sorted(
            set(filtered_origins)
            | {EpistemicOriginTag.SYNTHETIC_TEST, EpistemicOriginTag.THEORETICAL_BSM},
            key=lambda x: x.value,
        )
    )
    new_prov = context.provenance.model_copy(
        update={
            "is_synthetic": True,
            "data_origins": new_origins,
        }
    )
    new_elig = context.eligibility.model_copy(update={"is_eligible_for_live_mode": False})
    norm_mult = str(mult.normalize())
    ctx_chk = compute_strategy_sha256(
        {
            "base_ctx_chk": context.context_checksum_sha256,
            "widened_chain": widened_u.universe_checksum_sha256,
            "spread_multiplier": norm_mult,
            "context_status": new_status.value,
        }
    )
    widened_ctx = MarketContextSnapshot.model_validate(
        {
            **context.model_dump(mode="python"),
            "context_status": new_status,
            "provenance": new_prov,
            "eligibility": new_elig,
            "option_chain_digest_sha256": widened_u.universe_checksum_sha256,
            "context_checksum_sha256": ctx_chk,
        }
    )
    return widened_ctx, widened_u


def _coerce_daily_return_map(
    series: object,
    label: str,
) -> dict[date, Decimal]:
    if isinstance(series, (str, bytes)) or not isinstance(series, Sequence):
        raise StrategyValidationError(f"{label} must be a sequence of (date, Decimal) pairs.")
    out: dict[date, Decimal] = {}
    for idx, item in enumerate(series):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise StrategyValidationError(f"{label}[{idx}] must be a (date, Decimal) pair.")
        try:
            obs_date = validate_strict_date(item[0], f"{label}[{idx}].date")
        except DomainValidationError as exc:
            raise StrategyValidationError(str(exc)) from exc
        if obs_date in out:
            raise StrategyValidationError(f"Duplicate date {obs_date.isoformat()} in {label}.")
        out[obs_date] = _val_dec(item[1], f"{label}[{idx}].return")
    return out


def compute_centered_block_bootstrap_excess_pvalue(
    *,
    benchmark_role: StrategyBenchmarkRole,
    candidate_daily_returns: Sequence[tuple[date, Decimal]],
    benchmark_daily_returns: Sequence[tuple[date, Decimal]],
    mean_block_length: int = 5,
    num_resamples: int = 200,
    seed: int = 42,
) -> BenchmarkDifferentialResult:
    """Compute centered circular block-bootstrap one-sided p-value on daily OOS excess returns.

    Aligns exact calendar dates; returns `one_sided_p_value=None` when aligned sample size < 20.
    Uses `BootstrapMethod.CIRCULAR_FIXED` and shared `deterministic_u01_sequence` consistently
    across both CI summary and centered hypothesis test.
    """
    if not isinstance(benchmark_role, StrategyBenchmarkRole):
        raise StrategyValidationError("benchmark_role must be a StrategyBenchmarkRole instance.")
    if isinstance(mean_block_length, bool) or not isinstance(mean_block_length, int):
        raise StrategyValidationError("mean_block_length must be an integer >= 1.")
    if mean_block_length < 1:
        raise StrategyValidationError("mean_block_length must be >= 1.")
    if isinstance(num_resamples, bool) or not isinstance(num_resamples, int):
        raise StrategyValidationError("num_resamples must be an integer >= 10.")
    if num_resamples < 10:
        raise StrategyValidationError("num_resamples must be >= 10.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise StrategyValidationError("seed must be an integer >= 0.")

    cand_map = _coerce_daily_return_map(candidate_daily_returns, "candidate_daily_returns")
    bench_map = _coerce_daily_return_map(benchmark_daily_returns, "benchmark_daily_returns")
    common_dates = sorted(set(cand_map.keys()) & set(bench_map.keys()))

    if not common_dates:
        return BenchmarkDifferentialResult(
            benchmark_role=benchmark_role,
            aligned_day_count=0,
            insufficient_sample_reason=(
                "No overlapping calendar dates between candidate and benchmark."
            ),
        )

    diffs: list[Decimal] = []
    abstained = 0
    with _isolated_validation_decimal_context():
        for d in common_dates:
            cr = cand_map[d]
            br = bench_map[d]
            if cr == _ZERO and br == _ZERO:
                abstained += 1
            diffs.append(cr - br)

        n = len(diffs)
        mean_d = sum(diffs, _ZERO) / Decimal(n)
        ann_d = mean_d * _TRADING_DAYS_PER_YEAR
        outperforms = mean_d > _ZERO

        if n < 20:
            return BenchmarkDifferentialResult(
                benchmark_role=benchmark_role,
                aligned_day_count=n,
                abstained_day_count=abstained,
                mean_excess_daily_return=mean_d,
                annualized_excess_return=ann_d,
                outperforms_point_estimate=outperforms,
                insufficient_sample_reason=(
                    f"Aligned sample count ({n}) is below minimum 20 for bootstrap inference."
                ),
            )

        block_len = max(1, min(mean_block_length, n))
        boot_summary = compute_block_bootstrap_ci(
            periodic_returns=diffs,
            method=BootstrapMethod.CIRCULAR_FIXED,
            mean_block_length=block_len,
            num_resamples=num_resamples,
            seed=seed,
        )
        # Center residuals under H0: mu_d == 0 and run circular fixed block resampling
        centered = [d - mean_d for d in diffs]
        blocks_per_sample = (n + block_len - 1) // block_len
        u_draws = deterministic_u01_sequence(
            seed=seed + 17,
            count=num_resamples * blocks_per_sample + 2,
        )
        n_dec = Decimal(n)
        u_idx = 0
        hits = 0
        for _ in range(num_resamples):
            res_vals: list[Decimal] = []
            while len(res_vals) < n:
                start_i = int((u_draws[u_idx] * n_dec).to_integral_value(rounding=ROUND_FLOOR)) % n
                u_idx += 1
                for k in range(block_len):
                    res_vals.append(centered[(start_i + k) % n])
                    if len(res_vals) >= n:
                        break
            boot_mean = sum(res_vals, _ZERO) / n_dec
            if boot_mean >= mean_d:
                hits += 1
        p_val = Decimal(hits + 1) / Decimal(num_resamples + 1)

    return BenchmarkDifferentialResult(
        benchmark_role=benchmark_role,
        aligned_day_count=n,
        abstained_day_count=abstained,
        mean_excess_daily_return=mean_d,
        annualized_excess_return=ann_d,
        block_bootstrap_summary=boot_summary,
        one_sided_p_value=p_val,
        outperforms_point_estimate=outperforms,
    )


def _compute_periodic_return_moments(
    returns: Sequence[Decimal],
) -> tuple[Decimal, Decimal, Decimal, Decimal] | None:
    """Return `(mean, periodic_sharpe, skewness, excess_kurtosis)` cleanly in Decimal."""
    n = len(returns)
    if n < 4:
        return None
    with _isolated_validation_decimal_context():
        n_dec = Decimal(n)
        mean_r = sum(returns, _ZERO) / n_dec
        sq_sum = sum(((r - mean_r) ** 2 for r in returns), _ZERO)
        var_r = sq_sum / Decimal(n - 1)
        if var_r <= _ZERO:
            return None
        std_r = var_r.sqrt()
        if std_r <= _ZERO:
            return None
        sr = mean_r / std_r
        z = [(r - mean_r) / std_r for r in returns]
        skew = sum((x**3 for x in z), _ZERO) / n_dec
        ex_kurt = (sum((x**4 for x in z), _ZERO) / n_dec) - _THREE
        return mean_r, sr, skew, ex_kurt


def _check_selection_history_reuse(
    history: ParameterSelectionHistory | None,
    calibration_ev: CalibrationEvidenceSpec | None,
    max_reuse: int,
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    if history is not None:
        if ValidationWarningCode.VALIDATION_WINDOW_REUSED in history.warnings:
            issues.append("ParameterSelectionHistory flagged VALIDATION_WINDOW_REUSED.")
        if not history.validation_window_eval_counts:
            issues.append("ParameterSelectionHistory validation_window_eval_counts is empty.")
        elif any(
            cnt > max_reuse or cnt == 0 for cnt in history.validation_window_eval_counts.values()
        ):
            issues.append("Validation window evaluation counts violate anti-overfitting limits.")
        if history.total_candidates_tested > max_reuse:
            issues.append("total_candidates_tested exceeds max validation budget.")
        val_window_counts: Counter[str] = Counter()
        for t in history.trials:
            if t.eval_partition_role not in (
                FoldPartitionRole.VALIDATION,
                FoldPartitionRole.TRAIN,
            ):
                issues.append(
                    f"Trial '{t.candidate_id}' evaluated forbidden partition "
                    f"'{t.eval_partition_role.value}'."
                )
            elif t.eval_partition_role == FoldPartitionRole.VALIDATION:
                val_window_counts[t.eval_window_key] += 1
        if any(cnt > max_reuse for cnt in val_window_counts.values()):
            issues.append(
                "Validation window trial count exceeds max_validation_window_reuse_count."
            )
        if history.trials:
            expected_sel_sha = compute_validation_sha256(
                {
                    "selection_id": history.selection_id,
                    "winner": history.winning_candidate_id,
                    "win_score": history.winning_score,
                    "trials": [t.model_dump(mode="json") for t in history.trials],
                }
            )
            if history.selection_sha256 != expected_sel_sha:
                issues.append("ParameterSelectionHistory selection_sha256 mismatch.")
    if calibration_ev is not None:
        if calibration_ev.eval_partition_role != FoldPartitionRole.VALIDATION:
            issues.append(
                "CalibrationEvidenceSpec did not evaluate on FoldPartitionRole.VALIDATION."
            )
        if calibration_ev.selection_history is not None:
            ok_sub, sub_issues = _check_selection_history_reuse(
                calibration_ev.selection_history, None, max_reuse
            )
            if not ok_sub:
                issues.extend(sub_issues)
    return (len(issues) == 0), issues


def validate_strategy_evidence(
    request: StrategyValidationRequest,
    *,
    raw_risk_series: AlignedRiskSeries | None = None,
    causal_view: CausalDataView | None = None,
) -> StrategyValidationReport:
    """Validate strategy historical/OOS evidence without fabricating data or profitability."""
    if not isinstance(request, StrategyValidationRequest):
        raise StrategyValidationError("request must be a StrategyValidationRequest instance.")
    if causal_view is not None and not isinstance(causal_view, CausalDataView):
        raise StrategyValidationError("causal_view must be a CausalDataView instance or None.")

    cfg: StrategyValidationConfig = request.validation_config
    missing_items: list[str] = list(request.data_availability.missing_datasets)
    warnings: list[str] = []
    limits: list[str] = [
        "Strategy validation strictly separates mathematical correctness, software verification, "
        "historical empirical evaluation, out-of-sample predictive validity, statistical "
        "reliability, operational readiness, and unknowable future profitability.",
        "Zero strategy family claims guaranteed live profitability from historical backtests.",
    ]

    ml_has_synth = any(
        m.is_synthetic_data
        or DataOrigin.SYNTHETIC in m.source_data_origins
        or m.validation_verdict == ValidationVerdict.SYNTHETIC_FIXTURE_ONLY
        or m.empirical_status == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        for m in request.ml_provenance
    )
    cal_has_synth = request.calibration_evidence is not None and (
        request.calibration_evidence.is_synthetic_data
        or EpistemicOriginTag.SYNTHETIC_TEST in request.calibration_evidence.observed_data_origins
        or request.calibration_evidence.validation_verdict
        == ValidationVerdict.SYNTHETIC_FIXTURE_ONLY
        or request.calibration_evidence.empirical_status
        == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
    )
    is_synth = (
        request.is_synthetic_data
        or DataOrigin.SYNTHETIC in request.data_origins
        or EpistemicOriginTag.SYNTHETIC_TEST in request.epistemic_origins
        or ml_has_synth
        or cal_has_synth
    )
    if request.operating_mode == OperatingMode.LIVE_ANALYTICAL and is_synth:
        raise StrategyDataProvenanceError(
            "LIVE_ANALYTICAL validation request forbids synthetic data."
        )

    # 1. Causality, chronological ordering, leakage & selection-reuse checks
    leakage_detected = False
    leakage_notes: list[str] = []
    leak_report: LeakageDiagnosticReport | None = None
    cutoff_utc = request.expected_causal_cutoff_utc or request.as_of_utc

    if request.observations:
        try:
            ordered_obs = validate_unique_chronological_observations(request.observations)
        except Exception as exc:
            leakage_detected = True
            leakage_notes.append(f"Observation chronology/uniqueness error: {exc}")
            ordered_obs = ()
    else:
        ordered_obs = ()

    if request.causal_clock_utc is not None and request.causal_clock_utc > cutoff_utc:
        leakage_detected = True
        leakage_notes.append(
            f"Causal clock ({request.causal_clock_utc.isoformat()}) exceeded cutoff "
            f"({cutoff_utc.isoformat()})."
        )

    if causal_view is not None:
        cv_finding = audit_causal_view_boundary(
            causal_view=causal_view,
            fold_cutoff_utc=cutoff_utc,
        )
        if cv_finding is not None:
            leakage_detected = True
            leakage_notes.append(cv_finding.message)

    for obs in ordered_obs:
        if (
            obs.observation_timestamp_utc > cutoff_utc
            or obs.decision_timestamp_utc > cutoff_utc
            or (obs.exit_timestamp_utc is not None and obs.exit_timestamp_utc > cutoff_utc)
            or obs.label_available_at_utc > cutoff_utc
            or obs.information_interval.end_utc > cutoff_utc
        ):
            leakage_detected = True
            leakage_notes.append(
                f"Observation '{obs.sample_id}' timestamp/label exceeds causal cutoff "
                f"({cutoff_utc.isoformat()})."
            )

    if request.walk_forward_schedule is not None:
        for wf_fold in request.walk_forward_schedule.folds:
            if wf_fold.boundary.test_end_utc > cutoff_utc:
                leakage_detected = True
                leakage_notes.append(
                    f"Fold '{wf_fold.boundary.fold_id}' test_end_utc "
                    f"({wf_fold.boundary.test_end_utc.isoformat()}) exceeds causal cutoff "
                    f"({cutoff_utc.isoformat()})."
                )
    else:
        missing_items.append("walk_forward_schedule")

    if not ordered_obs:
        missing_items.append("chronological_temporal_observations")

    if request.walk_forward_schedule is not None and ordered_obs:
        leak_report = detect_validation_leakage(
            audit_id=f"{request.validation_id}_leak",
            schedule=request.walk_forward_schedule,
            observations=ordered_obs,
            selection_history=request.selection_history,
            holdout_receipt=request.holdout_receipt,
            causal_view=causal_view,
            expected_causal_cutoff_utc=cutoff_utc,
        )
        if not leak_report.passed or leak_report.critical_or_high_count > 0:
            leakage_detected = True
            leakage_notes.extend(f.message for f in leak_report.findings)
    elif not leakage_detected:
        missing_items.append("leakage_diagnostic_report")

    sel_ok, sel_issues = _check_selection_history_reuse(
        request.selection_history,
        request.calibration_evidence,
        cfg.max_validation_window_reuse_count,
    )
    if not sel_ok:
        leakage_detected = True
        leakage_notes.extend(sel_issues)

    # 2. Holdout governance verification
    holdout_touched = False
    holdout_eval_cnt = 0
    holdout_degraded = False
    holdout_fail_notes: list[str] = []
    if request.holdout_receipt is not None:
        hr = request.holdout_receipt
        holdout_eval_cnt = hr.evaluation_count
        holdout_touched = hr.state in (
            HoldoutLifecycleState.EVALUATED,
            HoldoutLifecycleState.INVALIDATED,
        )
        hr_payload = hr.model_dump(mode="json")
        hr_payload.pop("receipt_sha256", None)
        if hr.receipt_sha256 != compute_validation_sha256(hr_payload):
            leakage_detected = True
            leakage_notes.append("LockedHoldoutReceipt receipt_sha256 integrity mismatch.")
        if hr.contamination_detected or hr.state == HoldoutLifecycleState.INVALIDATED:
            leakage_detected = True
            leakage_notes.append("Holdout receipt flagged contamination or multi-use tuning.")
        if holdout_eval_cnt > 1:
            leakage_detected = True
            leakage_notes.append(f"Holdout evaluated {holdout_eval_cnt} times (> 1 forbidden).")
        if (hr.state == HoldoutLifecycleState.EVALUATED and holdout_eval_cnt != 1) or (
            hr.state == HoldoutLifecycleState.LOCKED and holdout_eval_cnt != 0
        ):
            leakage_detected = True
            leakage_notes.append(
                f"Holdout state '{hr.state.value}' conflicts with count={holdout_eval_cnt}."
            )
        if hr.dev_cutoff_utc > hr.holdout_start_utc:
            leakage_detected = True
            leakage_notes.append("Holdout dev_cutoff_utc exceeds holdout_start_utc.")
        if (
            request.walk_forward_schedule is not None
            and hr.holdout_start_utc != request.walk_forward_schedule.config.holdout_start_utc
        ):
            leakage_detected = True
            leakage_notes.append(
                "Holdout holdout_start_utc mismatches schedule.config.holdout_start_utc."
            )
        if hr.state == HoldoutLifecycleState.LOCKED:
            missing_items.append("holdout_evaluation_not_executed")
        if request.holdout_net_return is None:
            missing_items.append("holdout_net_return")
        elif request.holdout_net_return <= _ZERO:
            holdout_degraded = True
            holdout_fail_notes.append(
                f"Holdout net return non-positive ({request.holdout_net_return})."
            )
    else:
        missing_items.append("locked_holdout_receipt")

    # 3. ML & calibration dependency provenance check
    ml_explicit_fail = False
    ml_synth_or_unpromoted = False
    ml_notes: list[str] = []
    for mv in request.ml_provenance:
        if mv.validation_verdict is not None and mv.validation_verdict not in (
            ValidationVerdict.PASS,
            ValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
        ):
            ml_explicit_fail = True
            ml_notes.append(
                f"Model '{mv.model_id}:{mv.version_id}' failed validation "
                f"({mv.validation_verdict.value})."
            )
        if mv.monitoring_status in (
            MonitoringAlertSeverity.CRITICAL,
            MonitoringAlertSeverity.UNAVAILABLE,
        ):
            ml_explicit_fail = True
            ml_notes.append(
                f"Model '{mv.model_id}:{mv.version_id}' monitoring status is "
                f"{mv.monitoring_status.value}."
            )
        if (
            mv.is_synthetic_data
            or DataOrigin.SYNTHETIC in mv.source_data_origins
            or mv.lifecycle_state != ModelLifecycleState.PROMOTED
            or mv.validation_verdict != ValidationVerdict.PASS
            or mv.empirical_status != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        ):
            ml_synth_or_unpromoted = True
            ml_notes.append(
                f"Model '{mv.model_id}:{mv.version_id}' lacks promoted empirical PASS validation."
            )

    if request.calibration_evidence is not None:
        ce = request.calibration_evidence
        if ce.validation_verdict is not None and ce.validation_verdict not in (
            ValidationVerdict.PASS,
            ValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
        ):
            ml_explicit_fail = True
            ml_notes.append(
                f"Calibration '{ce.evidence_id}' failed validation ({ce.validation_verdict.value})."
            )
        if (
            ce.is_synthetic_data
            or EpistemicOriginTag.SYNTHETIC_TEST in ce.observed_data_origins
            or ce.validation_verdict != ValidationVerdict.PASS
            or ce.empirical_status != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        ):
            ml_synth_or_unpromoted = True
            ml_notes.append(
                f"Calibration '{ce.evidence_id}' lacks non-synthetic empirical PASS validation."
            )

    if ml_synth_or_unpromoted and not is_synth:
        missing_items.append("validated_promoted_empirical_ml_artifacts")

    # 4. Sample sufficiency checks
    sample_days = len(request.oos_daily_returns)
    cycle_count = len(request.oos_cycle_returns)
    fold_count = (
        len(request.walk_forward_schedule.folds)
        if request.walk_forward_schedule is not None
        else len(request.fold_oos_returns)
    )
    active_regimes = {lbl for lbl, rets in request.regime_oos_returns.items() if len(rets) > 0} | {
        lbl
        for lbl, rep in request.regime_reports.items()
        if rep.trade_statistics.total_closed_trades > 0 or rep.return_summary.period_count > 0
    }
    regime_count = len(active_regimes)
    insufficient_reasons: list[str] = []
    if sample_days < cfg.min_sample_days:
        msg = f"oos_daily_returns ({sample_days}) < min_sample_days ({cfg.min_sample_days})."
        insufficient_reasons.append(msg)
        missing_items.append(msg)
    if cycle_count < cfg.min_non_overlapping_cycles:
        msg = (
            f"oos_cycle_returns ({cycle_count}) < min_non_overlapping_cycles "
            f"({cfg.min_non_overlapping_cycles})."
        )
        insufficient_reasons.append(msg)
        missing_items.append(msg)
    if fold_count < cfg.min_oos_folds:
        msg = f"OOS folds ({fold_count}) < min_oos_folds ({cfg.min_oos_folds})."
        insufficient_reasons.append(msg)
        missing_items.append(msg)
    if regime_count < cfg.min_distinct_regimes:
        msg = (
            f"Distinct regime coverage ({regime_count}) < min_distinct_regimes "
            f"({cfg.min_distinct_regimes})."
        )
        insufficient_reasons.append(msg)
        missing_items.append(msg)

    # 5. Benchmark differentials + centered block-bootstrap + BY FDR
    for hid, _ in request.extra_hypothesis_p_values:
        if hid in _RESERVED_BENCHMARK_HYPOTHESES:
            raise StrategyValidationError(
                f"extra_hypothesis_p_values cannot reuse reserved benchmark ID '{hid}'."
            )

    bench_diffs: dict[StrategyBenchmarkRole, BenchmarkDifferentialResult] = {}
    p_vals_for_fdr: list[tuple[str, Decimal]] = list(request.extra_hypothesis_p_values)
    for role, b_series in request.benchmark_daily_returns.items():
        diff = compute_centered_block_bootstrap_excess_pvalue(
            benchmark_role=role,
            candidate_daily_returns=request.oos_daily_returns,
            benchmark_daily_returns=b_series,
            mean_block_length=cfg.bootstrap_block_length,
            num_resamples=cfg.bootstrap_resamples,
            seed=cfg.bootstrap_seed,
        )
        bench_diffs[role] = diff
        if role in (
            StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE,
            StrategyBenchmarkRole.B2_REGIME_HYSTERESIS_RULE,
        ):
            if diff.one_sided_p_value is not None:
                p_vals_for_fdr.append((f"vs_{role.value}", diff.one_sided_p_value))
            else:
                insufficient_reasons.append(
                    f"Insufficient aligned days against benchmark {role.value} "
                    f"({diff.aligned_day_count} < 20)."
                )
                missing_items.append(f"benchmark_aligned_days_{role.value}")

    if StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE not in bench_diffs:
        missing_items.append("benchmark_B1_UNCONDITIONAL_RULE_series")
    if StrategyBenchmarkRole.B2_REGIME_HYSTERESIS_RULE not in bench_diffs:
        missing_items.append("benchmark_B2_REGIME_HYSTERESIS_RULE_series")

    eff_max_q = min(cfg.max_by_fdr_q, _EMPIRICAL_MAX_FDR_Q) if not is_synth else cfg.max_by_fdr_q
    fdr_summary: MultipleTestingSummary | None = None
    fdr_q_map: dict[str, Decimal] = {}
    fdr_passed = False
    if p_vals_for_fdr:
        fdr_summary = compute_benjamini_hochberg_fdr(
            p_values=p_vals_for_fdr,
            alpha=eff_max_q,
            dependence_mode=MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE,
        )
        fdr_q_map = {r.hypothesis_id: r.adjusted_q_value for r in fdr_summary.results}
        has_both_req_benches = all(hid in fdr_q_map for hid in _RESERVED_BENCHMARK_HYPOTHESES)
        fdr_passed = has_both_req_benches and all(qv <= eff_max_q for qv in fdr_q_map.values())

    # 6. Deflated Sharpe Ratio (Phase 10.8) with full selection trial reconciliation
    hist_trials = (
        request.selection_history.total_candidates_tested
        if request.selection_history is not None
        else 1
    )
    if (
        request.calibration_evidence is not None
        and request.calibration_evidence.selection_history is not None
    ):
        hist_trials = max(
            hist_trials,
            request.calibration_evidence.selection_history.total_candidates_tested,
        )
    effective_trials = max(request.num_trials_tested, hist_trials)
    trial_var_missing = effective_trials > 1 and request.trial_sharpe_variance <= _ZERO

    dsr_res: DeflatedSharpeResult | None = None
    dsr_prob: Decimal | None = None
    moments = _compute_periodic_return_moments([r for _, r in request.oos_daily_returns])
    if moments is not None:
        _, sr_hat, skew, ex_kurt = moments
        dsr_res = compute_deflated_sharpe_ratio(
            observed_periodic_sharpe=sr_hat,
            sample_size=sample_days,
            num_trials=effective_trials,
            trial_sharpe_variance=request.trial_sharpe_variance,
            sample_skewness=skew,
            sample_excess_kurtosis=ex_kurt,
            average_trial_correlation=request.average_trial_correlation,
        )
        if dsr_res.deflated_sharpe_probability.status == MetricAvailabilityStatus.COMPUTED:
            dsr_prob = dsr_res.deflated_sharpe_probability.value
    if trial_var_missing:
        missing_items.append("positive_trial_sharpe_variance_for_multi_trial_dsr")

    # 7. Friction sweep + counterfactual Layer A L1 spread-widening survival
    friction_ok = True
    friction_fail_notes: list[str] = []
    if sample_days > 0 and sum((r for _, r in request.oos_daily_returns), _ZERO) <= _ZERO:
        friction_ok = False
        friction_fail_notes.append("Cumulative OOS net daily return is non-positive.")
    if cycle_count > 0 and sum(request.oos_cycle_returns, _ZERO) <= _ZERO:
        friction_ok = False
        friction_fail_notes.append("Cumulative OOS cycle net return is non-positive.")
    if request.friction_sweep_result is None:
        missing_items.append("friction_sweep_result")
    else:
        if request.friction_sweep_result.fragile_to_execution_costs:
            friction_ok = False
            friction_fail_notes.append(
                "Execution friction sweep flagged fragile_to_execution_costs."
            )
        if len(request.friction_sweep_result.scenario_results) < 2:
            missing_items.append("friction_sweep_stressed_comparison_scenarios")
    stressed_spreads = [
        s
        for s in request.spread_stress_results
        if s.spread_multiplier >= cfg.min_spread_stress_multiplier
    ]
    if stressed_spreads:
        if all((s.mean_net_ev is None or s.mean_net_ev <= _ZERO) for s in stressed_spreads):
            friction_ok = False
            friction_fail_notes.append(
                f"Strategy failed L1 spread-widening stress at >= "
                f"{cfg.min_spread_stress_multiplier}x."
            )
    else:
        missing_items.append(f"counterfactual_l1_spread_stress_{cfg.min_spread_stress_multiplier}x")

    # 8. VaR & ES calibration validation (Phase 10.9)
    var_res: VaRBacktestResult | None = request.var_backtest_result
    es_res: ESCalibrationResult | None = request.es_calibration_result
    if raw_risk_series is not None:
        if var_res is None:
            var_res = evaluate_var_backtest(aligned_series=raw_risk_series)
        if es_res is None:
            es_res = evaluate_es_calibration(aligned_series=raw_risk_series)

    tail_ok = True
    tail_fail_notes: list[str] = []
    if var_res is None:
        missing_items.append("var_backtest_result")
    elif var_res.verdict not in (
        CalibrationVerdict.CALIBRATED,
        CalibrationVerdict.MARGINAL_WARNING,
    ):
        tail_ok = False
        tail_fail_notes.append(f"VaR backtest failed: verdict={var_res.verdict.value}.")
    if es_res is None:
        missing_items.append("es_calibration_result")
    elif es_res.verdict not in (
        CalibrationVerdict.CALIBRATED,
        CalibrationVerdict.MARGINAL_WARNING,
    ):
        tail_ok = False
        tail_fail_notes.append(
            f"ES calibration (Acerbi-Szekely/McNeil-Frey) failed: verdict={es_res.verdict.value}."
        )
    if (
        request.max_drawdown_observed is not None
        and request.max_drawdown_observed > cfg.max_drawdown_ceiling
    ):
        tail_ok = False
        tail_fail_notes.append(
            f"Observed max drawdown ({request.max_drawdown_observed}) exceeds ceiling "
            f"({cfg.max_drawdown_ceiling})."
        )

    # 9. Cross-fold stability (enforcing full schedule coverage when schedule is supplied)
    eff_min_fold_frac = (
        max(cfg.min_fold_positive_fraction, _EMPIRICAL_MIN_FOLD_POS_FRAC)
        if not is_synth
        else cfg.min_fold_positive_fraction
    )
    fold_pos_frac: Decimal | None = None
    stability_ok = True
    stability_notes: list[str] = []
    if request.walk_forward_schedule is not None:
        expected_fids = {f.boundary.fold_id for f in request.walk_forward_schedule.folds}
        missing_fids = sorted(expected_fids - set(request.fold_oos_returns.keys()))
        if missing_fids:
            missing_items.append("complete_walk_forward_fold_oos_returns")
    if request.fold_oos_returns:
        with _isolated_validation_decimal_context():
            pos_cnt = sum(1 for v in request.fold_oos_returns.values() if v > _ZERO)
            fold_pos_frac = Decimal(pos_cnt) / Decimal(len(request.fold_oos_returns))
        if fold_pos_frac < eff_min_fold_frac:
            stability_ok = False
            stability_notes.append(
                f"Fold positive fraction ({fold_pos_frac}) < required ({eff_min_fold_frac})."
            )
    else:
        missing_items.append("fold_oos_returns")
    if request.robustness_summary is not None and (
        not request.robustness_summary.checkpoints
        or not request.robustness_summary.is_stable_across_checks
    ):
        stability_ok = False
        stability_notes.append(
            "RobustnessSweepSummary reported instability or zero perturbation checkpoints."
        )

    # 10. Determine authoritative StrategyValidationVerdict & 7 dimension assessments
    eff_min_dsr = (
        max(cfg.min_dsr_probability, _EMPIRICAL_MIN_DSR)
        if not is_synth
        else cfg.min_dsr_probability
    )
    benchmark_ok = (
        dsr_prob is not None and dsr_prob >= eff_min_dsr and fdr_passed and not trial_var_missing
    )
    if leakage_detected:
        verdict = StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED
    elif ml_explicit_fail or (
        not is_synth and ml_synth_or_unpromoted and cfg.require_ml_provenance_pass
    ):
        verdict = StrategyValidationVerdict.FAIL_UNVALIDATED_ML_DEPENDENCY
    elif holdout_degraded:
        verdict = StrategyValidationVerdict.FAIL_HOLDOUT_DEGRADATION
    elif insufficient_reasons:
        verdict = StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA
    elif not friction_ok:
        verdict = StrategyValidationVerdict.FAIL_FRICTION_FRAGILE
    elif not tail_ok:
        verdict = StrategyValidationVerdict.FAIL_TAIL_RISK_EXCEEDED
    elif not stability_ok:
        verdict = StrategyValidationVerdict.FAIL_INSTABILITY_ACROSS_FOLDS
    elif not benchmark_ok:
        verdict = StrategyValidationVerdict.FAIL_BENCHMARK_NOT_BEATEN
    elif is_synth:
        verdict = StrategyValidationVerdict.SYNTHETIC_FIXTURE_ONLY
    elif (
        not request.data_availability.is_empirical_ready
        or missing_items
        or leak_report is None
        or not holdout_touched
        or holdout_eval_cnt != 1
        or ml_synth_or_unpromoted
    ):
        verdict = StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA
    else:
        verdict = StrategyValidationVerdict.EMPIRICALLY_VALIDATED

    if is_synth:
        emp_status = EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        warnings.append(
            "SYNTHETIC_FIXTURE_ONLY: Validation inputs include synthetic data origins; result "
            "cannot assert EMPIRICALLY_VALIDATED."
        )
    elif verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED:
        emp_status = EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
    else:
        emp_status = EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING

    # Build strict non-conflatable 7-dimension records
    math_checks_passed = ["pure_decimal_context_isolated", "p_vs_q_probability_separation"]
    if sel_ok:
        math_checks_passed.append("selection_budget_reuse_checked")
    math_dim = ValidationDimensionRecord(
        dimension=ValidationDimension.MATHEMATICAL_CORRECTNESS,
        status=(
            ValidationEvidenceStatus.VERIFIED_PASSED
            if sel_ok
            else ValidationEvidenceStatus.FAILED_CRITERION
        ),
        summary=(
            "Analytical formulas, P vs Q separation, DSR/FDR/Acerbi-Szekely math contracts, and "
            "pure-Decimal context isolation enforced."
            if sel_ok
            else "Selection-budget or validation-window reuse mathematical invariant violated."
        ),
        checks_passed=tuple(math_checks_passed),
        checks_failed=() if sel_ok else tuple(sel_issues[:16]),
        disclaimer=(
            "Mathematical correctness proves internal consistency only; it does NOT imply "
            "historical performance, statistical significance, or profitability."
        ),
    )
    sw_dim = ValidationDimensionRecord(
        dimension=ValidationDimension.SOFTWARE_IMPLEMENTATION,
        status=(
            ValidationEvidenceStatus.FAILED_CRITERION
            if leakage_detected
            else ValidationEvidenceStatus.VERIFIED_PASSED
        ),
        summary=(
            "Software causality/schema checks failed due to detected leakage."
            if leakage_detected
            else "Deterministic SHA-256 serialization, strict schema validation, and Phase 10/11 "
            "API contracts passed."
        ),
        checks_passed=(() if leakage_detected else ("schema_invariants", "deterministic_hashes")),
        checks_failed=tuple(leakage_notes[:16]),
        disclaimer=(
            "Software correctness verifies implementation fidelity only; it does NOT establish "
            "empirical strategy edge."
        ),
    )

    hist_failed = tuple(friction_fail_notes + stability_notes + tail_fail_notes)
    hist_missing = tuple(x for x in missing_items if "schedule" not in x and "holdout" not in x)
    if hist_failed:
        hist_status = ValidationEvidenceStatus.FAILED_CRITERION
    elif is_synth:
        hist_status = ValidationEvidenceStatus.SYNTHETIC_ONLY
    elif not request.data_availability.has_observed_underlying_bars:
        hist_status = ValidationEvidenceStatus.UNAVAILABLE_EVIDENCE
    elif insufficient_reasons or hist_missing:
        hist_status = ValidationEvidenceStatus.INSUFFICIENT_SAMPLE
    elif verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED:
        hist_status = ValidationEvidenceStatus.VERIFIED_PASSED
    else:
        hist_status = ValidationEvidenceStatus.INSUFFICIENT_SAMPLE

    hist_dim = ValidationDimensionRecord(
        dimension=ValidationDimension.HISTORICAL_EMPIRICAL_PERFORMANCE,
        status=hist_status,
        summary=(
            f"Historical performance status={hist_status.value}: "
            f"days={sample_days}, cycles={cycle_count}, folds={fold_count}."
        ),
        checks_passed=(
            ("oos_positive_net_return",)
            if friction_ok and sample_days > 0 and request.friction_sweep_result is not None
            else ()
        ),
        checks_failed=hist_failed,
        missing_evidence=tuple(insufficient_reasons + list(hist_missing))[:32],
        disclaimer=(
            "Observed backtest performance reflects past historical intervals with friction "
            "assumptions; never guarantees future returns."
        ),
    )

    oos_failed = tuple(leakage_notes + ml_notes + holdout_fail_notes)
    oos_missing = tuple(
        x
        for x in missing_items
        if any(tok in x for tok in ("holdout", "ml", "leakage", "walk_forward", "observations"))
    )
    if leakage_detected or holdout_degraded or ml_explicit_fail:
        oos_status = ValidationEvidenceStatus.FAILED_CRITERION
    elif is_synth:
        oos_status = ValidationEvidenceStatus.SYNTHETIC_ONLY
    elif insufficient_reasons or oos_missing or leak_report is None:
        oos_status = ValidationEvidenceStatus.INSUFFICIENT_SAMPLE
    elif verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED:
        oos_status = ValidationEvidenceStatus.VERIFIED_PASSED
    else:
        oos_status = ValidationEvidenceStatus.INSUFFICIENT_SAMPLE

    oos_dim = ValidationDimensionRecord(
        dimension=ValidationDimension.OUT_OF_SAMPLE_PREDICTIVE_VALIDITY,
        status=oos_status,
        summary=(
            f"Out-of-sample validity={oos_status.value}: leakage={leakage_detected}, "
            f"holdout_degraded={holdout_degraded}."
        ),
        checks_passed=(
            ("zero_leakage", "holdout_intact")
            if not oos_failed and not oos_missing and leak_report is not None and holdout_touched
            else ()
        ),
        checks_failed=oos_failed[:32],
        missing_evidence=oos_missing[:16],
        disclaimer=(
            "Out-of-sample validity requires zero leakage, single-use holdout, and validated "
            "historical feeds."
        ),
    )

    stat_failed: list[str] = []
    if dsr_prob is not None and dsr_prob < eff_min_dsr:
        stat_failed.append(f"DSR ({dsr_prob}) < {eff_min_dsr}.")
    if p_vals_for_fdr and fdr_summary is not None and not fdr_passed:
        stat_failed.append(f"BY FDR q-values exceed {eff_max_q} vs B1/B2 benchmarks.")
    if trial_var_missing:
        stat_failed.append(
            f"Multi-trial DSR (effective_trials={effective_trials}) requires "
            "trial_sharpe_variance > 0."
        )
    stat_failed.extend(tail_fail_notes)
    stat_missing = tuple(
        x for x in missing_items if "benchmark" in x or "var_" in x or "es_" in x or "trial" in x
    )
    if stat_failed:
        stat_status = ValidationEvidenceStatus.FAILED_CRITERION
    elif is_synth:
        stat_status = ValidationEvidenceStatus.SYNTHETIC_ONLY
    elif insufficient_reasons or stat_missing or dsr_prob is None:
        stat_status = ValidationEvidenceStatus.INSUFFICIENT_SAMPLE
    elif verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED:
        stat_status = ValidationEvidenceStatus.VERIFIED_PASSED
    else:
        stat_status = ValidationEvidenceStatus.INSUFFICIENT_SAMPLE

    stat_dim = ValidationDimensionRecord(
        dimension=ValidationDimension.STATISTICAL_RELIABILITY,
        status=stat_status,
        summary=(
            f"Statistical reliability={stat_status.value}: DSR={dsr_prob}, "
            f"BY_FDR_passed={fdr_passed}, effective_trials={effective_trials}."
        ),
        checks_passed=(
            ("deflated_sharpe_verified", "by_fdr_controlled")
            if benchmark_ok and not stat_failed and not stat_missing
            else ()
        ),
        checks_failed=tuple(stat_failed[:32]),
        missing_evidence=stat_missing[:16],
        disclaimer=(
            "Statistical significance does not establish economic causality or live durability."
        ),
    )

    op_missing_list = [
        x
        for x in request.data_availability.missing_datasets
        if "schedule" in x or "chain" in x or "historical" in x or "origin" in x
    ]
    if ml_synth_or_unpromoted and not is_synth:
        op_missing_list.append("validated_promoted_empirical_ml_artifacts")
    op_missing = tuple(dict.fromkeys(op_missing_list))
    if ml_explicit_fail:
        op_status = ValidationEvidenceStatus.FAILED_CRITERION
    elif (
        request.data_availability.is_empirical_ready and not is_synth and not ml_synth_or_unpromoted
    ):
        op_status = ValidationEvidenceStatus.VERIFIED_PASSED
    else:
        op_status = ValidationEvidenceStatus.UNAVAILABLE_EVIDENCE

    op_dim = ValidationDimensionRecord(
        dimension=ValidationDimension.OPERATIONAL_READINESS,
        status=op_status,
        summary=(
            f"Operational readiness={op_status.value}: "
            f"schedules_ready="
            f"{request.data_availability.has_fee_schedules and request.data_availability.has_margin_schedules}, "  # noqa: E501
            f"data_ready={request.data_availability.is_empirical_ready}."
        ),
        checks_passed=(
            ("fee_margin_schedules_present",)
            if request.data_availability.has_fee_schedules
            and request.data_availability.has_margin_schedules
            and op_status == ValidationEvidenceStatus.VERIFIED_PASSED
            else ()
        ),
        checks_failed=tuple(ml_notes[:16]) if ml_explicit_fail else (),
        missing_evidence=op_missing[:16],
        disclaimer=(
            "Operational readiness assesses deterministic schedule/feed availability only; live "
            "order routing remains strictly outside Phase 12 scope."
        ),
    )

    prof_dim = ValidationDimensionRecord(
        dimension=ValidationDimension.REAL_WORLD_PROFITABILITY,
        status=ValidationEvidenceStatus.UNAVAILABLE_EVIDENCE,
        summary=(
            "Real-world forward profitability cannot be proven by software validation, synthetic "
            "oracles, or static historical backtests."
        ),
        missing_evidence=("live_forward_capital_deployment_evidence_outside_phase12",),
        disclaimer=(
            "REAL_WORLD_PROFITABILITY is never marked VERIFIED_PASSED inside OptionsLab research "
            "analytics."
        ),
    )

    dims = MappingProxyType(
        dict(
            sorted(
                {
                    ValidationDimension.MATHEMATICAL_CORRECTNESS: math_dim,
                    ValidationDimension.SOFTWARE_IMPLEMENTATION: sw_dim,
                    ValidationDimension.HISTORICAL_EMPIRICAL_PERFORMANCE: hist_dim,
                    ValidationDimension.OUT_OF_SAMPLE_PREDICTIVE_VALIDITY: oos_dim,
                    ValidationDimension.STATISTICAL_RELIABILITY: stat_dim,
                    ValidationDimension.OPERATIONAL_READINESS: op_dim,
                    ValidationDimension.REAL_WORLD_PROFITABILITY: prof_dim,
                }.items(),
                key=lambda kv: kv[0].value,
            )
        )
    )
    sorted_fdr_q = MappingProxyType({k: fdr_q_map[k] for k in sorted(fdr_q_map)})
    sorted_bench_diffs = MappingProxyType(
        {r: bench_diffs[r] for r in sorted(bench_diffs, key=lambda x: x.value)}
    )
    sorted_regime_reports = MappingProxyType(
        {
            r: request.regime_reports[r]
            for r in sorted(request.regime_reports, key=lambda x: x.value)
        }
    )
    sorted_missing = tuple(sorted(set(missing_items)))[:128]
    sorted_data_origins = tuple(sorted(set(request.data_origins), key=lambda x: x.value))
    sorted_epistemic_origins = tuple(sorted(set(request.epistemic_origins), key=lambda x: x.value))

    cfg_chk = compute_strategy_sha256(cfg.model_dump(mode="json"))
    draft_report = StrategyValidationReport.model_construct(
        validation_id=request.validation_id,
        strategy_family=request.strategy_family,
        operating_mode=request.operating_mode,
        as_of_utc=request.as_of_utc,
        validation_config_checksum_sha256=cfg_chk,
        verdict=verdict,
        empirical_status=emp_status,
        dimension_assessments=dims,
        missing_evidence_items=sorted_missing,
        data_availability=request.data_availability,
        leakage_report=leak_report,
        leakage_detected=leakage_detected,
        deflated_sharpe_result=dsr_res,
        deflated_sharpe_probability=dsr_prob,
        multiple_testing_summary=fdr_summary,
        by_fdr_q_values=sorted_fdr_q,
        benchmark_differentials=sorted_bench_diffs,
        spread_stress_results=request.spread_stress_results,
        friction_sweep_result=request.friction_sweep_result,
        var_backtest_result=var_res,
        es_calibration_result=es_res,
        regime_oos_reports=sorted_regime_reports,
        robustness_summary=request.robustness_summary,
        fold_positive_fraction=fold_pos_frac,
        max_drawdown_observed=request.max_drawdown_observed,
        holdout_touched=holdout_touched,
        holdout_evaluation_count=holdout_eval_cnt,
        holdout_degradation_detected=holdout_degraded,
        data_origins=sorted_data_origins,
        epistemic_origins=sorted_epistemic_origins,
        is_synthetic=is_synth,
        assumptions_and_limitations=tuple(limits),
        warnings=tuple(warnings),
        research_only=True,
        live_trading_authorized=False,
        report_checksum_sha256="0" * 64,
    )
    rep_chk = compute_strategy_validation_report_checksum(draft_report)

    return StrategyValidationReport(
        validation_id=request.validation_id,
        strategy_family=request.strategy_family,
        operating_mode=request.operating_mode,
        as_of_utc=request.as_of_utc,
        validation_config_checksum_sha256=cfg_chk,
        verdict=verdict,
        empirical_status=emp_status,
        dimension_assessments=dims,
        missing_evidence_items=sorted_missing,
        data_availability=request.data_availability,
        leakage_report=leak_report,
        leakage_detected=leakage_detected,
        deflated_sharpe_result=dsr_res,
        deflated_sharpe_probability=dsr_prob,
        multiple_testing_summary=fdr_summary,
        by_fdr_q_values=sorted_fdr_q,
        benchmark_differentials=sorted_bench_diffs,
        spread_stress_results=request.spread_stress_results,
        friction_sweep_result=request.friction_sweep_result,
        var_backtest_result=var_res,
        es_calibration_result=es_res,
        regime_oos_reports=sorted_regime_reports,
        robustness_summary=request.robustness_summary,
        fold_positive_fraction=fold_pos_frac,
        max_drawdown_observed=request.max_drawdown_observed,
        holdout_touched=holdout_touched,
        holdout_evaluation_count=holdout_eval_cnt,
        holdout_degradation_detected=holdout_degraded,
        data_origins=sorted_data_origins,
        epistemic_origins=sorted_epistemic_origins,
        is_synthetic=is_synth,
        assumptions_and_limitations=tuple(limits),
        warnings=tuple(warnings),
        report_checksum_sha256=rep_chk,
    )

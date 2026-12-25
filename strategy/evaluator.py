"""Quantitative Strategy Evaluation Engine (Component D, Phase 12.4).

Evaluates validated Stage 12.3 StrategyCandidateSpec instances strictly under explicit
Physical (P) vs Risk-Neutral (Q) probability separation, reusing Phase 2-8 payoff,
BSM pricing, analytical Greeks, scenario grid, and empirical VaR/ES engines alongside
Phase 10 execution slippage, brokerage, statutory charges, and LONG ITM exercise STT.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from decimal import (
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    Decimal,
    DefaultContext,
    localcontext,
)

from backtesting.execution.enums import ChargeRoundingRule, FreezeQuantityPolicy, OrderSide
from backtesting.execution.exceptions import FeeScheduleError
from backtesting.execution.fees import (
    VersionedFeeSchedule,
    VersionedFeeScheduleRegistry,
)
from core.enums import (
    BarInterval,
    BoundStatus,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    OptionType,
    PositionDirection,
    ProbabilityMeasure,
    SettlementType,
    ShockMode,
)
from core.exceptions import OptionsLabError
from core.models.market_data import HistoricalOHLCVSeries
from core.models.risk import LegMarketContext
from core.models.scenario import (
    ScenarioEvaluationResult,
    ScenarioGridSpec,
)
from core.models.strategy import Strategy
from core.models.strategy_payoff import StrategyPayoffReport
from core.pricing import calculate_bsm_contract_price, calculate_d1_d2
from core.risk import (
    calculate_strategy_greeks,
    compute_empirical_var_es,
)
from core.scenario import evaluate_strategy_scenario_grid
from core.strategy_payoff import analyze_strategy_payoff
from core.validators import CALCULATION_DECIMAL_PRECISION
from core.volatility import calculate_implied_volatility
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import HistoricalPriceBar
from ml.calibration.enums import CalibrationAvailabilityStatus
from ml.calibration.models import CalibratedForecastOutput
from ml.forecasting.enums import ForecastStatus
from ml.monitoring.enums import MonitoringAlertSeverity
from ml.targets.enums import TargetUnit
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from strategy.enums import (
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    MarketContextStatus,
    OperatingMode,
    PhysicalDistributionSource,
    RejectionReasonCode,
    StrategyFamily,
    StrategySupportLevel,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyEligibilityError,
    StrategyEvaluationError,
    StrategyResourceLimitError,
    StrategyValidationError,
)
from strategy.models import (
    CandidateGenerationResult,
    CapitalAndRiskSummary,
    ChainContractQuote,
    ChainQuoteUniverse,
    CostAndFrictionSummary,
    MarketContextSnapshot,
    MeasuredMetricValue,
    ModelProvenanceSummary,
    ProbabilityMeasureMetadata,
    RiskNeutralBenchmarkProxy,
    StrategyCandidateSpec,
    StrategyEvaluationBatchResult,
    StrategyEvaluationConfig,
    StrategyEvaluationMetrics,
    StrategyLegSpec,
    StrategyRejectionRecord,
    compute_strategy_sha256,
)

__all__ = [
    "evaluate_strategy_candidate",
    "evaluate_strategy_candidates",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_PAISE_QUANT = Decimal("0.01")
_DAYS_PER_YEAR = Decimal("365")
_MAX_CHILD_SLICES_PER_LEG = 50
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)

# 8-point Gauss-Legendre nodes/weights on [-1, 1] for Student-t CDF integration (< 1e-13 err)
_GL8_NODES: tuple[float, ...] = (
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
)
_GL8_WEIGHTS: tuple[float, ...] = (
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
)


@contextmanager
def _isolated_eval_decimal_context() -> Iterator[None]:
    """Execute evaluation Decimal arithmetic isolated from caller precision & traps."""
    with localcontext(DefaultContext) as dec_ctx:
        dec_ctx.prec = CALCULATION_DECIMAL_PRECISION
        dec_ctx.rounding = ROUND_HALF_EVEN
        yield


def _float_to_decimal(value: float, field_name: str, *, places: int = 10) -> Decimal:
    """Safely convert finite float output at numerical boundary via string formatting."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise StrategyEvaluationError(
            f"Non-finite floating-point value computed for '{field_name}': {value!r}."
        )
    dec = Decimal(f"{float(value):.{places}f}").normalize()
    if dec == _ZERO:
        return _ZERO
    return dec


def _quantize_money(value: Decimal) -> Decimal:
    return value.quantize(_PAISE_QUANT, rounding=ROUND_HALF_EVEN)


def _std_norm_cdf_float(x: float) -> float:
    if x < 0.0:
        return 0.5 * math.erfc(-x / _SQRT_2)
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _std_norm_inv_cdf_float(p: float) -> float:
    """Deterministic bracketed bisection normal inverse CDF in float64."""
    if not (0.0 < p < 1.0):
        raise StrategyEvaluationError(f"Normal quantile p must lie in (0, 1); got {p}.")
    if p == 0.5:
        return 0.0
    lo, hi = -12.0, 12.0
    while _std_norm_cdf_float(lo) > p and lo > -40.0:
        lo *= 2.0
    while _std_norm_cdf_float(hi) < p and hi < 40.0:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _std_norm_cdf_float(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _student_t_cdf_pos(x: float, df: int) -> float:
    """Exact Student-t CDF for x >= 0 via bounded-domain trig Gauss-Legendre quadrature."""
    if x <= 0.0:
        return 0.5
    sqrt_df = math.sqrt(df)
    theta_max = math.atan2(x, sqrt_df)
    c_norm = math.exp(math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi))
    cos_power = df - 1
    panels = 8
    step = theta_max / panels
    total = 0.0
    for p_idx in range(panels):
        a = p_idx * step
        b = (p_idx + 1) * step
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        panel_sum = 0.0
        for node, weight in zip(_GL8_NODES, _GL8_WEIGHTS, strict=True):
            theta = mid + half * node
            panel_sum += weight * (math.cos(theta) ** cos_power)
        total += half * panel_sum
    cdf = 0.5 + c_norm * total
    return min(max(cdf, 0.5), 1.0 - 1e-15)


def _student_t_inv_cdf_float(p: float, df: int) -> float:
    """Deterministic Student-t inverse CDF via bracket expansion + bisection (< 1e-12 err)."""
    if not (0.0 < p < 1.0):
        raise StrategyEvaluationError(f"Student-t quantile p must lie in (0, 1); got {p}.")
    if abs(p - 0.5) < 1e-15:
        return 0.0
    if p < 0.5:
        return -_student_t_inv_cdf_float(1.0 - p, df)
    lo, hi = 0.0, 2.0
    while _student_t_cdf_pos(hi, df) < p and hi < 1e5:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf_pos(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _van_der_corput(index: int, base: int = 2) -> float:
    """Deterministic Halton/van-der-Corput low-discrepancy sample in (0, 1)."""
    out = 0.0
    f = 1.0 / base
    i = index + 1
    while i > 0:
        out += f * (i % base)
        i //= base
        f /= base
    return min(max(out, 1e-6), 1.0 - 1e-6)


def _bsm_option_value_float64(
    *,
    is_call: bool,
    spot: float,
    strike: float,
    time_to_exp: float,
    rate: float,
    vol: float,
) -> float:
    """Fast isolated C-math BSM valuation for physical M-path numerical integration only."""
    if spot <= 0.0:
        return 0.0 if is_call else strike * math.exp(-rate * max(time_to_exp, 0.0))
    if time_to_exp <= 0.0:
        return max(spot - strike, 0.0) if is_call else max(strike - spot, 0.0)
    if vol <= 0.0:
        pv_k = strike * math.exp(-rate * time_to_exp)
        return max(spot - pv_k, 0.0) if is_call else max(pv_k - spot, 0.0)
    vol_sqrt_t = vol * math.sqrt(time_to_exp)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * time_to_exp) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc = math.exp(-rate * time_to_exp)
    if is_call:
        return max(0.0, spot * _std_norm_cdf_float(d1) - strike * disc * _std_norm_cdf_float(d2))
    return max(0.0, strike * disc * _std_norm_cdf_float(-d2) - spot * _std_norm_cdf_float(-d1))


@dataclass(frozen=True, slots=True)
class _PhysicalDistribution:
    source: PhysicalDistributionSource
    status: EvaluationMetricStatus
    log_returns: tuple[float, ...]
    vol_noise_stds: tuple[float, ...]
    sigma_fwd_mean: float | None
    sigma_band_half: float
    target_unit: TargetUnit | None
    forecast_issue_utc: datetime | None
    horizon_scaled_proxy: bool
    student_t_df: int | None
    provenance_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    disagreement_log_returns: tuple[float, ...]
    note: str
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ResolvedLegEvalInputs:
    leg_spec: StrategyLegSpec
    chain_quote: ChainContractQuote
    leg_context: LegMarketContext
    fee_schedule: VersionedFeeSchedule
    t_exp: Decimal
    iv: Decimal
    entry_half_spread: Decimal
    entry_slippage_per_unit: Decimal


def _expiry_target_timestamp(
    exp: date,
    valuation_ts: datetime,
    calendar: HistoricalExchangeCalendar | None,
) -> datetime:
    if calendar is not None:
        try:
            bounds = calendar.session_bounds_utc(exp, known_as_of_utc=valuation_ts)
            if bounds:
                return max(end_dt for _, _, end_dt in bounds)
        except OptionsLabError:
            pass
    day_mid = datetime.combine(exp, time(10, 0), tzinfo=UTC)
    exp_end = datetime.combine(exp, time(23, 59, 59, 999_999), tzinfo=UTC)
    return exp_end if valuation_ts > day_mid else day_mid


def _validate_top_level_inputs(
    *,
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    evaluation_config: StrategyEvaluationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    calendar: HistoricalExchangeCalendar | None,
) -> None:
    if not isinstance(context, MarketContextSnapshot):
        raise StrategyValidationError("context must be a MarketContextSnapshot instance.")
    if not isinstance(chain_universe, ChainQuoteUniverse):
        raise StrategyValidationError("chain_universe must be a ChainQuoteUniverse instance.")
    if not isinstance(evaluation_config, StrategyEvaluationConfig):
        raise StrategyValidationError(
            "evaluation_config must be a StrategyEvaluationConfig instance."
        )
    if not isinstance(fee_registry, VersionedFeeScheduleRegistry):
        raise StrategyValidationError(
            "fee_registry must be a VersionedFeeScheduleRegistry instance."
        )
    if calendar is not None and not isinstance(calendar, HistoricalExchangeCalendar):
        raise StrategyValidationError(
            "calendar must be a HistoricalExchangeCalendar instance or None."
        )

    if chain_universe.underlying_asset != context.underlying_asset:
        raise StrategyContextError(
            "chain_universe.underlying_asset mismatches context.underlying_asset."
        )
    if chain_universe.risk_free_rate != context.risk_free_rate:
        raise StrategyContextError("chain_universe.risk_free_rate mismatches context.")
    if chain_universe.valuation_timestamp > context.as_of_utc:
        raise StrategyContextError("chain_universe.valuation_timestamp exceeds context.as_of_utc.")
    if chain_universe.retrieved_at > context.as_of_utc:
        raise StrategyContextError("chain_universe.retrieved_at exceeds context.as_of_utc.")
    if (
        context.option_chain_digest_sha256 is None
        or chain_universe.universe_checksum_sha256 != context.option_chain_digest_sha256
    ):
        raise StrategyDataProvenanceError(
            "chain_universe.universe_checksum_sha256 mismatches context.option_chain_digest_sha256."
        )

    is_live = context.operating_mode == OperatingMode.LIVE_ANALYTICAL
    if is_live and (
        context.provenance.is_synthetic
        or EpistemicOriginTag.SYNTHETIC_TEST in context.provenance.data_origins
    ):
        raise StrategyDataProvenanceError(
            "LIVE_ANALYTICAL mode strictly rejects synthetic market context."
        )
    if not context.eligibility.is_eligible_for_recommendation_generation or (
        is_live and context.context_status != MarketContextStatus.VALID_OBSERVED
    ):
        raise StrategyEligibilityError(
            f"MarketContext '{context.context_id}' is ineligible for strategy evaluation "
            f"(status={context.context_status.value})."
        )


def _extract_forward_vol_assumption(
    vol_fc: CalibratedForecastOutput | None,
) -> tuple[float | None, float, float, tuple[EpistemicOriginTag, ...], bool]:
    """Convert calibrated volatility forecast into annualized mean, half-band & coverage."""
    if vol_fc is None or vol_fc.raw_forecast.status != ForecastStatus.VALID:
        return None, 0.0, 0.90, (), False
    pt = vol_fc.raw_forecast.point_prediction
    if pt is None or not math.isfinite(pt):
        return None, 0.0, 0.90, (), False

    unit = vol_fc.raw_forecast.prediction_unit

    def _to_ann_vol(raw_val: float) -> float | None:
        if not math.isfinite(raw_val):
            return None
        if unit == TargetUnit.ANNUALIZED_VOLATILITY:
            return raw_val if raw_val > 0.0 else None
        if unit == TargetUnit.ANNUALIZED_VARIANCE:
            return math.sqrt(raw_val) if raw_val > 0.0 else None
        if unit == TargetUnit.LOG_VARIANCE:
            if raw_val > 20.0 or raw_val < -20.0:
                return None
            return math.sqrt(math.exp(raw_val))
        return None

    sigma_mid = _to_ann_vol(pt)
    if sigma_mid is None:
        return None, 0.0, 0.90, (), False

    half_band = 0.0
    nominal_cov = 0.90
    iv_out = vol_fc.prediction_interval
    if iv_out is not None and iv_out.status == CalibrationAvailabilityStatus.AVAILABLE:
        v_lo = _to_ann_vol(iv_out.lower_bound)
        v_hi = _to_ann_vol(iv_out.upper_bound)
        if v_lo is not None and v_hi is not None and v_hi >= v_lo:
            half_band = 0.5 * (v_hi - v_lo)
            nominal_cov = float(iv_out.nominal_coverage)

    is_synth = (
        vol_fc.provenance.is_synthetic_source
        or DataOrigin.SYNTHETIC in vol_fc.raw_forecast.provenance.source_data_origins
        or (
            iv_out is not None
            and (iv_out.is_synthetic_source or DataOrigin.SYNTHETIC in iv_out.source_data_origins)
        )
    )
    origins = (
        (EpistemicOriginTag.SYNTHETIC_TEST,)
        if is_synth
        else (EpistemicOriginTag.ML_CALIBRATED_EMPIRICAL,)
    )
    return sigma_mid, half_band, nominal_cov, origins, is_synth


def _is_ml_forecast_empirically_valid(
    fc: CalibratedForecastOutput,
    *,
    context: MarketContextSnapshot,
    require_prediction_interval: bool = True,
) -> tuple[bool, str | None]:
    """Verify ML forecast causality, mode-level synthetic exclusion, and provenance."""
    raw = fc.raw_forecast
    if raw.canonical_instrument_id != context.underlying_asset.asset_id:
        raise StrategyContextError(
            f"ML forecast '{raw.target_id}' instrument mismatches snapshot underlying_asset."
        )
    if (
        raw.issue_timestamp_utc > context.as_of_utc
        or raw.feature_availability_cutoff_utc > context.as_of_utc
        or raw.provenance.training_cutoff_utc > context.as_of_utc
    ):
        raise StrategyContextError(
            f"ML forecast '{raw.target_id}' contains future timestamp beyond as_of_utc."
        )
    if (
        fc.provenance.calibration_end_utc is not None
        and fc.provenance.calibration_end_utc > context.as_of_utc
    ):
        raise StrategyContextError(
            f"ML forecast '{raw.target_id}' provenance calibration_end_utc exceeds as_of_utc."
        )
    iv_out = fc.prediction_interval
    if iv_out is not None and iv_out.calibration_end_utc > context.as_of_utc:
        raise StrategyContextError(f"ML prediction_interval '{raw.target_id}' exceeds as_of_utc.")

    is_live = context.operating_mode == OperatingMode.LIVE_ANALYTICAL
    is_synth = (
        fc.provenance.is_synthetic_source
        or DataOrigin.SYNTHETIC in raw.provenance.source_data_origins
        or (
            iv_out is not None
            and (iv_out.is_synthetic_source or DataOrigin.SYNTHETIC in iv_out.source_data_origins)
        )
    )
    if is_live and is_synth:
        raise StrategyDataProvenanceError(
            f"LIVE_ANALYTICAL strictly rejects synthetic ML forecast '{raw.target_id}'."
        )

    if raw.status != ForecastStatus.VALID or raw.point_prediction is None:
        return False, f"Forecast '{raw.target_id}' status is not VALID."
    if require_prediction_interval and (
        iv_out is None or iv_out.status != CalibrationAvailabilityStatus.AVAILABLE
    ):
        return False, f"Forecast '{raw.target_id}' lacks AVAILABLE prediction_interval."

    if is_live:
        if DataOrigin.OBSERVED not in raw.provenance.source_data_origins:
            return False, f"ML forecast '{raw.target_id}' lacks OBSERVED provenance in LIVE mode."
        matched_prov: tuple[str, ModelProvenanceSummary] | None = None
        for target_key, prov in context.provenance.model_provenance_by_target.items():
            if prov.model_id == raw.model_id and prov.version_id == raw.model_version:
                matched_prov = (target_key, prov)
                break
        if matched_prov is None:
            return (
                False,
                f"ML forecast '{raw.target_id}' lacks ModelProvenanceSummary for LIVE use.",
            )
        target_key, prov = matched_prov
        if (
            prov.is_synthetic_data
            or prov.lifecycle_state.value != "PROMOTED"
            or prov.validation_verdict != ValidationVerdict.PASS
            or prov.empirical_status != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            or prov.monitoring_status
            in (MonitoringAlertSeverity.CRITICAL, MonitoringAlertSeverity.UNAVAILABLE)
        ):
            return False, f"ML model provenance '{target_key}' unvalidated/unpromoted for LIVE use."
    return True, None


def _extract_historical_bars_list(
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None,
    *,
    context: MarketContextSnapshot,
    min_obs: int,
) -> tuple[list[float], bool, bool, str | None]:
    """Validate and extract chronological daily closes strictly <= as_of_utc."""
    if historical_bars is None:
        return [], False, False, "No historical_bars supplied."
    if isinstance(historical_bars, HistoricalOHLCVSeries):
        if (
            historical_bars.asset.asset_id != context.underlying_asset.asset_id
            or historical_bars.asset.currency != context.underlying_asset.currency
        ):
            raise StrategyContextError("historical_bars asset/currency mismatches snapshot.")
        if historical_bars.interval != BarInterval.ONE_DAY:
            return [], False, False, "Empirical return mode requires BarInterval.ONE_DAY bars."
        if historical_bars.retrieved_at > context.as_of_utc:
            raise StrategyContextError("HistoricalOHLCVSeries leaks retrieved_at beyond as_of_utc.")
        src_upper = historical_bars.source.strip().upper()
        is_synth_series = any(tok in src_upper for tok in ("MOCK", "SYNTH"))
        valid_ohlcv = []
        seen_adj_s: bool | None = None
        for ohlcv_bar in historical_bars.bars:
            if ohlcv_bar.bar_timestamp > context.as_of_utc:
                raise StrategyContextError("OHLCVBar leaks bar_timestamp beyond as_of_utc.")
            bar_src_upper = ohlcv_bar.source.strip().upper()
            if any(tok in bar_src_upper for tok in ("MOCK", "SYNTH")):
                is_synth_series = True
            if ohlcv_bar.quality_status != DataQualityStatus.VALID:
                continue
            has_adj = ohlcv_bar.adjusted_close is not None
            if seen_adj_s is None:
                seen_adj_s = has_adj
            elif seen_adj_s != has_adj:
                raise StrategyContextError("Mixed adjusted and unadjusted historical closes.")
            valid_ohlcv.append(ohlcv_bar)
        if context.operating_mode == OperatingMode.LIVE_ANALYTICAL and is_synth_series:
            return [], False, True, "LIVE_ANALYTICAL rejects synthetic historical_bars."
        valid_ohlcv.sort(key=lambda b: b.bar_timestamp)
        closes_s = [
            float(b.adjusted_close if b.adjusted_close is not None else b.close)
            for b in valid_ohlcv
        ]
        if len(closes_s) < min_obs:
            return (
                [],
                False,
                is_synth_series,
                f"Insufficient historical daily bars ({len(closes_s)} < {min_obs}).",
            )
        return closes_s, True, is_synth_series, None
    if isinstance(historical_bars, Sequence) and not isinstance(historical_bars, (str, bytes)):
        bars = tuple(historical_bars)
    else:
        raise StrategyValidationError(
            "historical_bars must be HistoricalOHLCVSeries, HistoricalPriceBar sequence, or None."
        )

    valid_bars: list[HistoricalPriceBar] = []
    seen_adjusted: bool | None = None
    is_synth = False
    for bar in bars:
        if not isinstance(bar, HistoricalPriceBar):
            raise StrategyValidationError("historical_bars entries must be HistoricalPriceBar.")
        if bar.canonical_instrument_id != context.underlying_asset.asset_id:
            return [], False, False, "HistoricalPriceBar underlying mismatches context asset."
        if bar.currency != context.underlying_asset.currency:
            return [], False, False, "HistoricalPriceBar currency mismatches context asset."
        if bar.interval != BarInterval.ONE_DAY:
            return [], False, False, "Empirical return mode requires BarInterval.ONE_DAY bars."
        if (
            bar.available_at_utc > context.as_of_utc
            or bar.observation_timestamp_utc > context.as_of_utc
        ):
            raise StrategyContextError(
                "HistoricalPriceBar leaks future timestamp beyond as_of_utc."
            )
        if bar.provenance.data_origin == DataOrigin.SYNTHETIC or any(
            tok in bar.provenance.source.strip().upper() for tok in ("MOCK", "SYNTH")
        ):
            is_synth = True
        if bar.quality_status != DataQualityStatus.VALID:
            continue
        has_adj = bar.adjusted_close is not None
        if seen_adjusted is None:
            seen_adjusted = has_adj
        elif seen_adjusted != has_adj:
            raise StrategyContextError("Mixed adjusted and unadjusted historical closes.")
        valid_bars.append(bar)

    if context.operating_mode == OperatingMode.LIVE_ANALYTICAL and is_synth:
        return [], False, True, "LIVE_ANALYTICAL rejects synthetic historical_bars."

    valid_bars.sort(key=lambda b: b.observation_timestamp_utc)
    closes = [
        float(b.adjusted_close if b.adjusted_close is not None else b.close) for b in valid_bars
    ]
    if len(closes) < min_obs:
        return (
            [],
            False,
            is_synth,
            f"Insufficient historical daily bars ({len(closes)} < {min_obs}).",
        )
    return closes, True, is_synth, None


def _reconstruct_physical_distribution(
    *,
    context: MarketContextSnapshot,
    evaluation_config: StrategyEvaluationConfig,
    horizon_days: int,
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None,
) -> _PhysicalDistribution:
    """Construct P-measure forward log-return & vol dispersion distribution cleanly."""
    warnings: list[str] = []
    forecasts = context.forecasts
    ret_fc = forecasts.return_forecast if forecasts is not None else None
    vol_fc = forecasts.volatility_forecast if forecasts is not None else None

    sigma_fwd_mean: float | None = None
    sigma_band_half = 0.0
    vol_nominal_cov = 0.90
    vol_origins: tuple[EpistemicOriginTag, ...] = ()
    vol_is_synth = False
    vol_horizon_scaled = False
    if vol_fc is not None:
        vol_ok, vol_reason = _is_ml_forecast_empirically_valid(
            vol_fc, context=context, require_prediction_interval=False
        )
        if not vol_ok:
            if vol_reason is not None:
                warnings.append(vol_reason)
        else:
            v_h_bars = vol_fc.raw_forecast.horizon_bars
            if v_h_bars != horizon_days and not evaluation_config.allow_horizon_scaling:
                warnings.append(
                    f"ML volatility forecast horizon ({v_h_bars}d) mismatches evaluation horizon "
                    f"({horizon_days}d) with allow_horizon_scaling=False; ignored."
                )
            else:
                if v_h_bars != horizon_days:
                    vol_horizon_scaled = True
                    warnings.append(
                        f"HORIZON_SCALED_PROXY: ML volatility forecast horizon ({v_h_bars}d) "
                        f"applied to {horizon_days}d."
                    )
                (
                    sigma_fwd_mean,
                    sigma_band_half,
                    vol_nominal_cov,
                    vol_origins,
                    vol_is_synth,
                ) = _extract_forward_vol_assumption(vol_fc)

    vol_z_scale = max(1e-6, _std_norm_inv_cdf_float(0.5 * (1.0 + vol_nominal_cov)))
    m_paths = evaluation_config.mc_paths

    # Mode 1: ML_CALIBRATED_STUDENT_T
    if ret_fc is not None:
        ml_ok, ml_reason = _is_ml_forecast_empirically_valid(
            ret_fc, context=context, require_prediction_interval=True
        )
        if ml_ok and ret_fc.prediction_interval is not None:
            iv_out = ret_fc.prediction_interval
            h_bars = iv_out.horizon_bars
            horizon_scaled = vol_horizon_scaled
            if h_bars != horizon_days and not evaluation_config.allow_horizon_scaling:
                warnings.append(
                    f"ML return forecast horizon ({h_bars}d) mismatches evaluation horizon "
                    f"({horizon_days}d) with allow_horizon_scaling=False."
                )
            else:
                ret_scaled = h_bars != horizon_days
                if ret_scaled:
                    horizon_scaled = True
                    warnings.append(
                        f"HORIZON_SCALED_PROXY: ML return forecast scaled from {h_bars}d "
                        f"to {horizon_days}d."
                    )
                scale_mean = float(horizon_days) / float(h_bars) if ret_scaled else 1.0
                scale_disp = math.sqrt(scale_mean) if ret_scaled else 1.0
                raw_mid = float(iv_out.point_prediction)
                raw_lo = float(iv_out.lower_bound)
                raw_hi = float(iv_out.upper_bound)
                q_mid = raw_mid * scale_mean
                df = evaluation_config.physical_tail_student_t_df
                z_alpha = _student_t_inv_cdf_float(0.5 * (1.0 + iv_out.nominal_coverage), df)
                s_lo = max(0.0, (raw_mid - raw_lo) * scale_disp / z_alpha)
                s_hi = max(0.0, (raw_hi - raw_mid) * scale_disp / z_alpha)
                log_rets: list[float] = []
                vol_noises: list[float] = []
                for idx in range(m_paths):
                    p_u = (idx + 0.5) / m_paths
                    t_q = _student_t_inv_cdf_float(p_u, df)
                    r_j = q_mid + (s_lo * t_q if t_q < 0.0 else s_hi * t_q)
                    log_rets.append(max(-4.0, min(4.0, r_j)))
                    u_vol = _van_der_corput(idx, base=2)
                    vol_noises.append(
                        _std_norm_inv_cdf_float(u_vol) * sigma_band_half / vol_z_scale
                    )

                is_synth_ret = ret_fc.provenance.is_synthetic_source or (
                    DataOrigin.SYNTHETIC in ret_fc.raw_forecast.provenance.source_data_origins
                )
                origins_set = set(vol_origins)
                origins_set.add(
                    EpistemicOriginTag.SYNTHETIC_TEST
                    if is_synth_ret
                    else EpistemicOriginTag.ML_CALIBRATED_EMPIRICAL
                )
                disagree_rets: list[float] = []
                if ret_fc.model_disagreement is not None:
                    disagree_rets = [
                        max(-4.0, min(4.0, float(v) * scale_mean))
                        for v in ret_fc.model_disagreement.member_predictions.values()
                    ]
                    disagree_rets.append(max(-4.0, min(4.0, q_mid)))

                return _PhysicalDistribution(
                    source=PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T,
                    status=(
                        EvaluationMetricStatus.DEGRADED_PROXY
                        if horizon_scaled
                        else EvaluationMetricStatus.AVAILABLE
                    ),
                    log_returns=tuple(log_rets),
                    vol_noise_stds=tuple(vol_noises),
                    sigma_fwd_mean=sigma_fwd_mean,
                    sigma_band_half=sigma_band_half,
                    target_unit=ret_fc.raw_forecast.prediction_unit,
                    forecast_issue_utc=ret_fc.raw_forecast.issue_timestamp_utc,
                    horizon_scaled_proxy=horizon_scaled,
                    student_t_df=df,
                    provenance_origins=tuple(sorted(origins_set, key=lambda o: o.value)),
                    is_synthetic=(is_synth_ret or vol_is_synth),
                    disagreement_log_returns=tuple(disagree_rets),
                    note=(
                        f"Asymmetric Student-t(df={df}) calibrated predictive log-return "
                        f"distribution across {m_paths} stratified nodes."
                    ),
                    warnings=tuple(warnings),
                )
        elif ml_reason is not None:
            warnings.append(ml_reason)

    # Mode 2: HISTORICAL_EMPIRICAL_SCALED
    if evaluation_config.allow_empirical_historical_distribution:
        closes, bars_ok, bars_synth, bars_reason = _extract_historical_bars_list(
            historical_bars,
            context=context,
            min_obs=evaluation_config.min_historical_return_observations,
        )
        if bars_ok and len(closes) >= 2:
            h_bars = max(1, round(horizon_days * 252 / 365))
            daily_rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
            emp_h_rets = [
                math.log(closes[i] / closes[i - h_bars]) for i in range(h_bars, len(closes))
            ]
            if len(daily_rets) <= h_bars or len(emp_h_rets) < 5:
                warnings.append(
                    f"Insufficient rolling {h_bars}-bar return blocks ({len(emp_h_rets)} < 5) "
                    f"for empirical distribution over {horizon_days}d."
                )
            else:
                mean_d = sum(daily_rets) / len(daily_rets)
                var_d = sum((r - mean_d) ** 2 for r in daily_rets) / max(1, len(daily_rets) - 1)
                emp_daily_vol = math.sqrt(max(var_d, 1e-12))
                emp_h_vol = emp_daily_vol * math.sqrt(h_bars)
                target_vol_ann = (
                    sigma_fwd_mean
                    if sigma_fwd_mean is not None
                    else (
                        float(context.volatility_summary.trailing_hv_20d)
                        if (
                            context.volatility_summary is not None
                            and context.volatility_summary.trailing_hv_20d is not None
                            and context.volatility_summary.trailing_hv_20d > _ZERO
                        )
                        else emp_daily_vol * math.sqrt(252.0)
                    )
                )
                eff_years = (
                    (1.0 / 252.0) if (horizon_days == 1 and h_bars == 1) else (horizon_days / 365.0)
                )
                target_h_vol = target_vol_ann * math.sqrt(eff_years)
                scale_factor = target_h_vol / max(emp_h_vol, 1e-8)
                scaled_sorted = sorted(r * scale_factor for r in emp_h_rets)
                m_emp = len(scaled_sorted)
                emp_paths: list[float] = []
                vol_noises_emp: list[float] = []
                for idx in range(m_paths):
                    pos = ((idx + 0.5) / m_paths) * (m_emp - 1)
                    lo_i = math.floor(pos)
                    hi_i = min(m_emp - 1, lo_i + 1)
                    w = pos - lo_i
                    r_interp = (1.0 - w) * scaled_sorted[lo_i] + w * scaled_sorted[hi_i]
                    emp_paths.append(max(-4.0, min(4.0, r_interp)))
                    u_vol = _van_der_corput(idx, base=2)
                    vol_noises_emp.append(
                        _std_norm_inv_cdf_float(u_vol) * sigma_band_half / vol_z_scale
                    )

                origins_emp: set[EpistemicOriginTag] = set(vol_origins)
                origins_emp.add(
                    EpistemicOriginTag.SYNTHETIC_TEST
                    if bars_synth
                    else EpistemicOriginTag.DERIVED_ANALYTICS
                )
                return _PhysicalDistribution(
                    source=PhysicalDistributionSource.HISTORICAL_EMPIRICAL_SCALED,
                    status=(
                        EvaluationMetricStatus.DEGRADED_PROXY
                        if vol_horizon_scaled
                        else EvaluationMetricStatus.AVAILABLE
                    ),
                    log_returns=tuple(emp_paths),
                    vol_noise_stds=tuple(vol_noises_emp),
                    sigma_fwd_mean=sigma_fwd_mean,
                    sigma_band_half=sigma_band_half,
                    target_unit=TargetUnit.LOG_RETURN,
                    forecast_issue_utc=None,
                    horizon_scaled_proxy=vol_horizon_scaled,
                    student_t_df=None,
                    provenance_origins=tuple(sorted(origins_emp, key=lambda o: o.value)),
                    is_synthetic=(bars_synth or vol_is_synth),
                    disagreement_log_returns=(),
                    note=(
                        f"Empirical {len(emp_h_rets)} rolling {h_bars}-bar return blocks scaled "
                        f"to annualized volatility {target_vol_ann:.4f}."
                    ),
                    warnings=tuple(warnings),
                )
        elif historical_bars is not None and bars_reason is not None:
            warnings.append(bars_reason)

    # Mode 3: THEORETICAL_PROXY_GBM (strictly non-ML baseline proxy)
    hv_20d = (
        context.volatility_summary.trailing_hv_20d
        if context.volatility_summary is not None
        else None
    )
    if (
        evaluation_config.allow_theoretical_gbm_fallback
        and context.operating_mode != OperatingMode.LIVE_ANALYTICAL
        and hv_20d is not None
        and hv_20d > _ZERO
    ):
        r_ann = float(context.risk_free_rate)
        sig_ann = float(hv_20d)
        t_h = horizon_days / 365.0
        drift = (r_ann - 0.5 * sig_ann * sig_ann) * t_h
        vol_h = sig_ann * math.sqrt(t_h)
        gbm_paths = [
            max(-4.0, min(4.0, drift + vol_h * _std_norm_inv_cdf_float((idx + 0.5) / m_paths)))
            for idx in range(m_paths)
        ]
        vol_noises_gbm = [0.0] * m_paths
        warnings.append(
            "THEORETICAL_PROXY_GBM: No calibrated ML or empirical return series used; baseline GBM "
            "drift=risk_free_rate and trailing_hv_20d applied."
        )
        return _PhysicalDistribution(
            source=PhysicalDistributionSource.THEORETICAL_PROXY_GBM,
            status=EvaluationMetricStatus.DEGRADED_PROXY,
            log_returns=tuple(gbm_paths),
            vol_noise_stds=tuple(vol_noises_gbm),
            sigma_fwd_mean=None,
            sigma_band_half=0.0,
            target_unit=TargetUnit.LOG_RETURN,
            forecast_issue_utc=None,
            horizon_scaled_proxy=False,
            student_t_df=None,
            provenance_origins=(EpistemicOriginTag.THEORETICAL_BSM,),
            is_synthetic=context.provenance.is_synthetic,
            disagreement_log_returns=(),
            note=(
                f"Baseline GBM proxy using trailing_hv_20d={sig_ann:.4f} and drift r={r_ann:.4f} "
                f"over {horizon_days}d."
            ),
            warnings=tuple(warnings),
        )

    # Mode 4: DEGRADED_UNAVAILABLE (never fabricate a distribution)
    warnings.append(
        "DEGRADED_UNAVAILABLE: Physical P-measure forecast/empirical distribution unavailable; "
        "EV, POP_P, VaR, and ES remain None."
    )
    return _PhysicalDistribution(
        source=PhysicalDistributionSource.DEGRADED_UNAVAILABLE,
        status=EvaluationMetricStatus.UNAVAILABLE,
        log_returns=(),
        vol_noise_stds=(),
        sigma_fwd_mean=None,
        sigma_band_half=0.0,
        target_unit=None,
        forecast_issue_utc=None,
        horizon_scaled_proxy=False,
        student_t_df=None,
        provenance_origins=(EpistemicOriginTag.DERIVED_ANALYTICS,),
        is_synthetic=context.provenance.is_synthetic,
        disagreement_log_returns=(),
        note="No empirically valid or permitted physical return distribution supplied.",
        warnings=tuple(warnings),
    )


_PAISE_QUANT = Decimal("0.01")
_RUPEE_QUANT = Decimal("1")


def _round_charge_amount(raw_amount: Decimal, rule: ChargeRoundingRule) -> Decimal:
    """Quantize a non-negative statutory or brokerage fee matching backtesting rules."""
    if raw_amount < _ZERO or not raw_amount.is_finite():
        raise StrategyEvaluationError("Fee amount to round must be finite and non-negative.")
    if rule == ChargeRoundingRule.UNROUNDED:
        return raw_amount
    if rule == ChargeRoundingRule.HALF_EVEN_PAISE:
        return raw_amount.quantize(_PAISE_QUANT, rounding=ROUND_HALF_EVEN)
    if rule == ChargeRoundingRule.HALF_UP_PAISE:
        return raw_amount.quantize(_PAISE_QUANT, rounding=ROUND_HALF_UP)
    if rule == ChargeRoundingRule.HALF_EVEN_RUPEE:
        return raw_amount.quantize(_RUPEE_QUANT, rounding=ROUND_HALF_EVEN)
    return raw_amount.quantize(_RUPEE_QUANT, rounding=ROUND_HALF_UP)


def _compute_order_fee_fast(
    *,
    schedule: VersionedFeeSchedule,
    side: OrderSide,
    fill_price: Decimal,
    quantity: Decimal,
    multiplier: Decimal,
    freeze_quantity: Decimal | None,
    freeze_policy: FreezeQuantityPolicy,
    is_exercise_settlement: bool,
    settlement_spot: Decimal | None,
    physical_delivery_fee_rate: Decimal,
    settlement_type: SettlementType,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute exact Decimal fees matching VersionedFeeSchedule across close/exercise/delivery.

    Returns `(total_fee, stt_exercise_component, physical_delivery_component)`.
    """
    if is_exercise_settlement and settlement_spot is None:
        return _ZERO, _ZERO, _ZERO

    if is_exercise_settlement and settlement_type == SettlementType.PHYSICAL:
        assert settlement_spot is not None
        notional = settlement_spot * multiplier * quantity
        deliv_fee = _round_charge_amount(
            notional * physical_delivery_fee_rate, ChargeRoundingRule.HALF_EVEN_PAISE
        )
        return deliv_fee, _ZERO, deliv_fee

    if is_exercise_settlement and side != OrderSide.BUY:
        return _ZERO, _ZERO, _ZERO

    slice_qtys: list[Decimal]
    if (
        not is_exercise_settlement
        and freeze_policy == FreezeQuantityPolicy.SLICE_INTO_CHILD_ORDERS
        and freeze_quantity is not None
        and quantity > freeze_quantity
    ):
        slice_qtys = []
        rem = quantity
        while rem > _ZERO and len(slice_qtys) < _MAX_CHILD_SLICES_PER_LEG:
            step = min(rem, freeze_quantity)
            slice_qtys.append(step)
            rem -= step
        if rem > _ZERO:
            raise StrategyResourceLimitError(
                f"Exit quantity {quantity} exceeds max child slices ({_MAX_CHILD_SLICES_PER_LEG} * "
                f"{freeze_quantity})."
            )
    else:
        slice_qtys = [quantity]

    strict = schedule.strict_require_all_components
    total_fee = _ZERO
    total_stt_exercise = _ZERO
    for sq in slice_qtys:
        turnover = fill_price * multiplier * sq
        if schedule.brokerage_value is None:
            raise StrategyEvaluationError(
                f"Fee schedule '{schedule.schedule_id}' missing brokerage_value."
            )
        if schedule.brokerage_kind.value == "FLAT_PER_ORDER":
            brok = schedule.brokerage_value
        elif schedule.brokerage_kind.value == "FLAT_PER_CONTRACT":
            brok = sq * schedule.brokerage_value
        else:
            brok = turnover * schedule.brokerage_value
        brok = _round_charge_amount(brok, schedule.rounding_rule)
        if brok < schedule.brokerage_min_per_order:
            brok = _round_charge_amount(schedule.brokerage_min_per_order, schedule.rounding_rule)
        if schedule.brokerage_max_per_order is not None and brok > schedule.brokerage_max_per_order:
            brok = _round_charge_amount(schedule.brokerage_max_per_order, schedule.rounding_rule)

        exch = _rate_amt(
            turnover,
            schedule.exchange_txn_rate_on_premium,
            schedule.rounding_rule,
            strict=strict,
            field="exchange_txn_rate_on_premium",
            schedule_id=schedule.schedule_id,
        )
        clr = _rate_amt(
            turnover,
            schedule.clearing_charge_rate_on_premium,
            schedule.rounding_rule,
            strict=strict,
            field="clearing_charge_rate_on_premium",
            schedule_id=schedule.schedule_id,
        )
        sebi = _rate_amt(
            turnover,
            schedule.sebi_turnover_rate,
            schedule.rounding_rule,
            strict=strict,
            field="sebi_turnover_rate",
            schedule_id=schedule.schedule_id,
        )
        ipft = _rate_amt(
            turnover,
            schedule.ipft_rate_on_premium,
            schedule.rounding_rule,
            strict=strict,
            field="ipft_rate_on_premium",
            schedule_id=schedule.schedule_id,
        )
        other = _rate_amt(
            turnover,
            schedule.other_statutory_rate_on_premium,
            schedule.rounding_rule,
            strict=strict,
            field="other_statutory_rate_on_premium",
            schedule_id=schedule.schedule_id,
        )
        if is_exercise_settlement:
            assert settlement_spot is not None
            if schedule.stt_exercise_rate_on_settlement is None:
                raise StrategyEvaluationError(
                    f"Fee schedule '{schedule.schedule_id}' lacks stt_exercise_rate_on_settlement."
                )
            settle_notional = settlement_spot * multiplier * sq
            stt = _rate_amt(
                settle_notional,
                schedule.stt_exercise_rate_on_settlement,
                schedule.stt_rounding_rule,
                strict=strict,
                field="stt_exercise_rate_on_settlement",
                schedule_id=schedule.schedule_id,
            )
            stamp = _ZERO
            total_stt_exercise += stt
        else:
            stt = (
                _rate_amt(
                    turnover,
                    schedule.stt_sell_rate_on_premium,
                    schedule.stt_rounding_rule,
                    strict=strict,
                    field="stt_sell_rate_on_premium",
                    schedule_id=schedule.schedule_id,
                )
                if side == OrderSide.SELL
                else _ZERO
            )
            stamp = (
                _rate_amt(
                    turnover,
                    schedule.stamp_duty_buy_rate_on_premium,
                    schedule.rounding_rule,
                    strict=strict,
                    field="stamp_duty_buy_rate_on_premium",
                    schedule_id=schedule.schedule_id,
                )
                if side == OrderSide.BUY
                else _ZERO
            )
        taxable_base = brok + exch + clr + sebi + ipft
        gst = _rate_amt(
            taxable_base,
            schedule.gst_rate,
            schedule.rounding_rule,
            strict=strict,
            field="gst_rate",
            schedule_id=schedule.schedule_id,
        )
        total_fee += taxable_base + stt + stamp + gst + other
    return total_fee, total_stt_exercise, _ZERO


def _rate_amt(
    base: Decimal,
    rate: Decimal | None,
    rule: ChargeRoundingRule,
    *,
    strict: bool = False,
    field: str = "",
    schedule_id: str = "",
) -> Decimal:
    if rate is None:
        if strict:
            raise StrategyEvaluationError(
                f"Fee schedule '{schedule_id}' missing required component '{field}'."
            )
        return _ZERO
    if rate == _ZERO:
        return _ZERO
    return _round_charge_amount(base * rate, rule)


def _resolve_leg_inputs(
    *,
    candidate: StrategyCandidateSpec,
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    fee_registry: VersionedFeeScheduleRegistry,
    calendar: HistoricalExchangeCalendar | None,
) -> tuple[_ResolvedLegEvalInputs, ...]:
    quote_map = {q.contract.contract_id: q for q in chain_universe.entries}
    resolved: list[_ResolvedLegEvalInputs] = []
    as_of_date = context.as_of_utc.date()

    for ls in candidate.leg_specs:
        if ls.underlying_asset_id != context.underlying_asset.asset_id or (
            ls.currency != context.underlying_asset.currency
        ):
            raise StrategyEvaluationError(
                f"Candidate '{candidate.candidate_id}' leg '{ls.contract_id}' "
                "underlying/currency mismatches MarketContextSnapshot."
            )
        cq = quote_map.get(ls.contract_id)
        if cq is None:
            raise StrategyEvaluationError(
                f"Candidate '{candidate.candidate_id}' leg '{ls.contract_id}' missing from "
                "ChainQuoteUniverse."
            )
        hq = cq.historical_quote
        if (
            hq.available_at_utc > context.as_of_utc
            or hq.observation_timestamp_utc > context.as_of_utc
            or hq.quote_timestamp_utc > context.as_of_utc
        ):
            raise StrategyContextError(
                f"Leg quote '{ls.contract_id}' contains future timestamp beyond as_of_utc."
            )
        if (
            cq.data_quality != DataQualityStatus.VALID
            or cq.quote_grade == HistoricalDataGrade.REJECTED
        ):
            raise StrategyEvaluationError(
                f"Leg '{ls.contract_id}' quote failed quality/grade gate."
            )
        if context.operating_mode == OperatingMode.LIVE_ANALYTICAL and (
            hq.provenance.data_origin == DataOrigin.SYNTHETIC
            or ls.epistemic_origin == EpistemicOriginTag.SYNTHETIC_TEST
        ):
            raise StrategyDataProvenanceError(
                f"LIVE_ANALYTICAL prohibits synthetic leg quote '{ls.contract_id}'."
            )

        exp_ts = _expiry_target_timestamp(ls.expiration_date, context.as_of_utc, calendar)
        if exp_ts <= context.as_of_utc:
            raise StrategyEvaluationError(
                f"Contract '{ls.contract_id}' is already at or past expiration target timestamp."
            )
        exp_us = (
            (exp_ts - context.as_of_utc).days * 86_400_000_000
            + (exp_ts - context.as_of_utc).seconds * 1_000_000
            + (exp_ts - context.as_of_utc).microseconds
        )
        t_exp = Decimal(exp_us) / Decimal(365 * 86_400 * 1_000_000)

        iv = cq.bsm_implied_vol
        if (iv is None or iv <= _ZERO) and ls.mid_price is not None and ls.mid_price > _ZERO:
            try:
                solved = calculate_implied_volatility(
                    option_type=ls.option_type,
                    spot_price=context.spot_price,
                    strike_price=ls.strike_price,
                    time_to_expiration=t_exp,
                    risk_free_rate=context.risk_free_rate,
                    market_price=ls.mid_price,
                )
                if solved.implied_volatility > _ZERO:
                    iv = solved.implied_volatility
            except OptionsLabError:
                iv = None
        if iv is None or iv <= _ZERO:
            raise StrategyEvaluationError(
                f"Candidate '{candidate.candidate_id}' leg '{ls.contract_id}' lacks positive "
                "implied volatility."
            )

        rec = cq.canonical_record
        exchange = rec.exchange if rec is not None else context.underlying_asset.exchange
        if exchange is None:
            raise StrategyEvaluationError(
                f"Cannot determine exchange for fee schedule lookup on '{ls.contract_id}'."
            )
        segment = rec.segment if rec is not None else None
        # Attempt segment fallback from margin_snapshot / metadata or registry match
        fee_sched: VersionedFeeSchedule | None = None
        if segment is not None:
            try:
                fee_sched = fee_registry.resolve_schedule(
                    as_of_date=as_of_date,
                    exchange=exchange,
                    segment=segment,
                    currency=ls.currency,
                )
            except FeeScheduleError as exc:
                raise StrategyEvaluationError(f"Fee schedule lookup failed: {exc}") from exc
        else:
            # Resolve by matching schedule_id from candidate entry_transaction_cost
            sched_id = ls.entry_transaction_cost.schedule_id
            for sched in fee_registry.schedules:
                if (
                    sched.schedule_id == sched_id
                    and sched.exchange == exchange
                    and sched.currency == ls.currency
                    and sched.is_effective_on(as_of_date)
                ):
                    fee_sched = sched
                    break
            if fee_sched is None:
                raise StrategyEvaluationError(
                    f"Cannot resolve VersionedFeeSchedule '{sched_id}' for '{ls.contract_id}'."
                )

        half_sp = (ls.ask - ls.bid) / _TWO if ls.bid is not None and ls.ask is not None else _ZERO
        slip_u = (
            ls.entry_pricing.latency_slippage_per_unit
            + ls.entry_pricing.depth_impact_per_unit
            + ls.entry_pricing.fallback_spread_per_unit
        )

        l_ctx = LegMarketContext(
            contract_id=ls.contract_id,
            time_to_expiration=t_exp,
            risk_free_rate=context.risk_free_rate,
            volatility=iv,
            data_quality=cq.data_quality,
            source=ls.quote_source,
        )
        resolved.append(
            _ResolvedLegEvalInputs(
                leg_spec=ls,
                chain_quote=cq,
                leg_context=l_ctx,
                fee_schedule=fee_sched,
                t_exp=t_exp,
                iv=iv,
                entry_half_spread=half_sp,
                entry_slippage_per_unit=slip_u,
            )
        )
    return tuple(resolved)


def _compute_risk_neutral_proxy(
    *,
    candidate: StrategyCandidateSpec,
    resolved_legs: Sequence[_ResolvedLegEvalInputs],
    spot_price: Decimal,
    risk_free_rate: Decimal,
) -> RiskNeutralBenchmarkProxy:
    if len(resolved_legs) != 1:
        return RiskNeutralBenchmarkProxy(
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            metric_tag="RISK_NEUTRAL_ITM_PROXY",
            status=EvaluationMetricStatus.UNSUPPORTED,
            proxy_probability=None,
            note=(
                f"{candidate.family.value} is multi-leg and has no unique single-strike "
                "risk-neutral N(±d2) ITM proxy."
            ),
        )
    item = resolved_legs[0]
    d1d2 = calculate_d1_d2(
        spot_price=spot_price,
        strike_price=item.leg_spec.strike_price,
        time_to_expiration=item.t_exp,
        risk_free_rate=risk_free_rate,
        volatility=item.iv,
    )
    prob = d1d2.n_d2 if item.leg_spec.option_type == OptionType.CALL else d1d2.n_neg_d2
    desc = (
        "Risk-neutral Q-measure ITM probability N(d2) at expiry under BSM."
        if item.leg_spec.option_type == OptionType.CALL
        else "Risk-neutral Q-measure ITM probability N(-d2) for put strike K (distinct from POP_P)."
    )
    return RiskNeutralBenchmarkProxy(
        probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
        metric_tag="RISK_NEUTRAL_ITM_PROXY",
        status=EvaluationMetricStatus.AVAILABLE,
        proxy_probability=prob,
        note=desc,
    )


def _compute_baseline_mtm_value(
    *,
    strategy: Strategy,
    spot_price: Decimal,
    risk_free_rate: Decimal,
    resolved_legs: Sequence[_ResolvedLegEvalInputs],
) -> Decimal:
    total = _ZERO
    for leg, rleg in zip(strategy.legs, resolved_legs, strict=True):
        res = calculate_bsm_contract_price(
            contract=leg.contract,
            spot_price=spot_price,
            time_to_expiration=rleg.t_exp,
            risk_free_rate=risk_free_rate,
            volatility=rleg.iv,
        )
        sign = _ONE if leg.direction == PositionDirection.LONG else Decimal("-1")
        total += sign * res.theoretical_price * leg.quantity * leg.contract.multiplier
    return total


def _compute_leg_close_friction(
    *,
    rleg: _ResolvedLegEvalInputs,
    unit_val: Decimal,
    freeze_policy: FreezeQuantityPolicy,
    evaluation_config: StrategyEvaluationConfig,
) -> tuple[Decimal, Decimal]:
    """Compute closing fee and closing slippage (capping LONG worthless close slippage)."""
    ls = rleg.leg_spec
    if ls.direction == PositionDirection.LONG and unit_val <= _ZERO:
        return _ZERO, _ZERO
    mid_0 = ls.mid_price if (ls.mid_price is not None and ls.mid_price > _ZERO) else unit_val
    ratio = (unit_val / mid_0) if mid_0 > _ZERO else _ONE
    half_sp = max(rleg.entry_half_spread, rleg.entry_half_spread * max(_ONE, ratio))
    slip_per_unit = half_sp + rleg.entry_slippage_per_unit
    if ls.direction == PositionDirection.LONG:
        slip_per_unit = min(slip_per_unit, unit_val)
    close_slip = slip_per_unit * ls.quantity * ls.multiplier
    close_side = OrderSide.SELL if ls.direction == PositionDirection.LONG else OrderSide.BUY
    close_px = (
        max(_ZERO, unit_val - slip_per_unit)
        if close_side == OrderSide.SELL
        else unit_val + slip_per_unit
    )
    close_fee, _, _ = _compute_order_fee_fast(
        schedule=rleg.fee_schedule,
        side=close_side,
        fill_price=close_px,
        quantity=ls.quantity,
        multiplier=ls.multiplier,
        freeze_quantity=(
            rleg.chain_quote.canonical_record.freeze_quantity
            if rleg.chain_quote.canonical_record is not None
            else None
        ),
        freeze_policy=freeze_policy,
        is_exercise_settlement=False,
        settlement_spot=None,
        physical_delivery_fee_rate=evaluation_config.physical_delivery_fee_rate,
        settlement_type=ls.settlement_type,
    )
    return close_fee, close_slip


def _estimate_gap_exit_friction(
    *,
    resolved_legs: Sequence[_ResolvedLegEvalInputs],
    shock_pt: ScenarioEvaluationResult,
    freeze_policy: FreezeQuantityPolicy,
    evaluation_config: StrategyEvaluationConfig,
) -> Decimal:
    """Compute instantaneous closing friction across all legs for a ScenarioEvaluationResult."""
    total_friction = _ZERO
    for rleg, lval in zip(resolved_legs, shock_pt.leg_valuations, strict=True):
        close_fee, close_slip = _compute_leg_close_friction(
            rleg=rleg,
            unit_val=lval.shocked_unit_price,
            freeze_policy=freeze_policy,
            evaluation_config=evaluation_config,
        )
        total_friction += close_slip + close_fee
    return total_friction


def _compute_calendar_term_twist_worst_loss(
    *,
    candidate: StrategyCandidateSpec,
    spot_price: Decimal,
    risk_free_rate: Decimal,
    resolved_legs: Sequence[_ResolvedLegEvalInputs],
    freeze_policy: FreezeQuantityPolicy,
    evaluation_config: StrategyEvaluationConfig,
) -> Decimal:
    """Evaluate mixed-expiry non-uniform term-twist stress (+50% front / -35% back & inverse)."""
    min_dte_date = min(ls.expiration_date for ls in candidate.leg_specs)
    net_cf = candidate.net_initial_cash_flow
    worst_loss = _ZERO
    twist_pairs = ((Decimal("0.50"), Decimal("-0.35")), (Decimal("-0.35"), Decimal("0.50")))
    spot_shocks = tuple(dict.fromkeys([_ZERO, *evaluation_config.gap_spot_shocks_pct]))
    for spot_pct in spot_shocks:
        s_shock = spot_price * (_ONE + spot_pct)
        for dv_front, dv_back in twist_pairs:
            shocked_val = _ZERO
            twist_fric = _ZERO
            for rleg in resolved_legs:
                ls = rleg.leg_spec
                dv = dv_front if ls.expiration_date == min_dte_date else dv_back
                v_shock = min(
                    evaluation_config.vol_cap,
                    max(evaluation_config.vol_floor, rleg.iv * (_ONE + dv)),
                )
                pr = calculate_bsm_contract_price(
                    contract=ls.contract,
                    spot_price=s_shock,
                    time_to_expiration=rleg.t_exp,
                    risk_free_rate=risk_free_rate,
                    volatility=v_shock,
                ).theoretical_price
                sign = _ONE if ls.direction == PositionDirection.LONG else Decimal("-1")
                shocked_val += sign * pr * ls.quantity * ls.multiplier
                c_fee, c_slip = _compute_leg_close_friction(
                    rleg=rleg,
                    unit_val=pr,
                    freeze_policy=freeze_policy,
                    evaluation_config=evaluation_config,
                )
                twist_fric += c_fee + c_slip
            pnl = shocked_val + net_cf - twist_fric
            worst_loss = max(worst_loss, -pnl)
    return worst_loss


def _evaluate_candidate_impl(
    *,
    candidate: StrategyCandidateSpec,
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    evaluation_config: StrategyEvaluationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    physical_dist: _PhysicalDistribution,
    calendar: HistoricalExchangeCalendar | None,
) -> StrategyEvaluationMetrics:
    if not isinstance(candidate, StrategyCandidateSpec):
        raise StrategyValidationError("candidate must be a StrategyCandidateSpec instance.")
    if context.operating_mode == OperatingMode.LIVE_ANALYTICAL and (
        candidate.is_synthetic or EpistemicOriginTag.SYNTHETIC_TEST in candidate.data_origins
    ):
        raise StrategyDataProvenanceError(
            f"LIVE_ANALYTICAL strictly prohibits synthetic candidate '{candidate.candidate_id}'."
        )
    if candidate.support_level == StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG:
        raise StrategyEligibilityError(
            f"Strategy family '{candidate.family.value}' is unsupported for evaluation."
        )
    if (
        evaluation_config.require_dividend_free_window
        and evaluation_config.has_known_ex_dividend_in_window
        and any(ls.settlement_type == SettlementType.PHYSICAL for ls in candidate.leg_specs)
    ):
        raise StrategyEligibilityError(
            f"Candidate '{candidate.candidate_id}' carries PHYSICAL equity options crossing an "
            "ex-dividend window under q=0 BSM (EX_DIVIDEND_CARRY_BLOCKED)."
        )

    as_of_date = context.as_of_utc.date()
    min_dte = min((ls.expiration_date - as_of_date).days for ls in candidate.leg_specs)
    h_days = (
        evaluation_config.evaluation_horizon_days
        if evaluation_config.evaluation_horizon_days is not None
        else candidate.evaluation_horizon_days
    )
    if min_dte < 1 or h_days < 1 or h_days > min_dte:
        raise StrategyEvaluationError(
            f"Evaluation horizon ({h_days}d) must satisfy 1 <= h <= min_dte ({min_dte}d) for "
            f"'{candidate.candidate_id}'."
        )
    is_terminal_expiry = (
        h_days == min_dte
        and candidate.support_level == StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY
    )

    resolved_legs = _resolve_leg_inputs(
        candidate=candidate,
        context=context,
        chain_universe=chain_universe,
        fee_registry=fee_registry,
        calendar=calendar,
    )
    leg_contexts = [r.leg_context for r in resolved_legs]

    payoff_report: StrategyPayoffReport | None = None
    if candidate.support_level == StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY:
        payoff_report = analyze_strategy_payoff(candidate.strategy)

    greeks = calculate_strategy_greeks(
        candidate.strategy,
        spot_price=context.spot_price,
        leg_contexts=leg_contexts,
        allow_stale_contexts=True,
    )
    baseline_val = _compute_baseline_mtm_value(
        strategy=candidate.strategy,
        spot_price=context.spot_price,
        risk_free_rate=context.risk_free_rate,
        resolved_legs=resolved_legs,
    )
    inception_mtm_minus_entry = baseline_val + candidate.net_initial_cash_flow

    grid_spec = ScenarioGridSpec(
        grid_id=f"gap_{candidate.candidate_id}",
        spot_shocks=evaluation_config.gap_spot_shocks_pct,
        spot_shock_mode=ShockMode.RELATIVE,
        vol_shocks=evaluation_config.gap_vol_shocks_rel,
        vol_shock_mode=ShockMode.RELATIVE,
        rate_shocks=(_ZERO,),
        horizon_calendar_days_list=(_ZERO,),
    )
    scenario_grid = evaluate_strategy_scenario_grid(
        candidate.strategy,
        spot_price=context.spot_price,
        leg_contexts=leg_contexts,
        grid_spec=grid_spec,
        allow_stale_contexts=True,
        include_taylor_attribution=False,
    )

    freeze_policy = evaluation_config.exit_freeze_policy
    worst_gap_loss = _ZERO
    for pt in scenario_grid.points:
        pt_fric = _estimate_gap_exit_friction(
            resolved_legs=resolved_legs,
            shock_pt=pt,
            freeze_policy=freeze_policy,
            evaluation_config=evaluation_config,
        )
        pt_loss = max(_ZERO, -(pt.inception_net_pnl - pt_fric))
        if pt_loss > worst_gap_loss:
            worst_gap_loss = pt_loss

    warnings_list: list[str] = list(physical_dist.warnings)
    if candidate.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY:
        twist_loss = _compute_calendar_term_twist_worst_loss(
            candidate=candidate,
            spot_price=context.spot_price,
            risk_free_rate=context.risk_free_rate,
            resolved_legs=resolved_legs,
            freeze_policy=freeze_policy,
            evaluation_config=evaluation_config,
        )
        worst_gap_loss = max(worst_gap_loss, twist_loss)
        warnings_list.append(
            "CALENDAR_TERM_TWIST_PROXY: front/back non-uniform vol twist evaluated via per-leg "
            "BSM repricing; continuous inter-expiry IV interpolation unavailable in Phase 6."
        )

    if any(ls.settlement_type == SettlementType.PHYSICAL for ls in candidate.leg_specs):
        warnings_list.append(
            "PHYSICAL_DELIVERY_EXPOSURE: physical-settled equity contract carries assignment/"
            "delivery obligations if held ITM at expiry."
        )

    risk_neutral_proxy = _compute_risk_neutral_proxy(
        candidate=candidate,
        resolved_legs=resolved_legs,
        spot_price=context.spot_price,
        risk_free_rate=context.risk_free_rate,
    )

    entry_gross_prem_cf = candidate.strategy.net_premium_cash_flow
    known_open_fee = candidate.total_entry_transaction_cost
    est_entry_slip = candidate.estimated_entry_slippage_cost

    # Max profit / max loss normalization (positive loss magnitudes)
    if payoff_report is not None:
        max_prof_b = payoff_report.max_profit.status
        max_prof_amt = payoff_report.max_profit.net_pnl
        max_loss_b = payoff_report.max_loss.status
        max_loss_mag = (
            max(_ZERO, -payoff_report.max_loss.net_pnl)
            if payoff_report.max_loss.net_pnl is not None
            else None
        )
        if (
            candidate.family == StrategyFamily.CASH_SECURED_PUT
            and candidate.csp_collateral is not None
        ):
            max_loss_mag = candidate.csp_collateral.max_loss_at_zero
    else:
        max_prof_b = BoundStatus.FINITE
        max_prof_amt = None
        max_loss_b = BoundStatus.FINITE
        max_loss_mag = None

    cap_req = candidate.capital_required
    if cap_req <= _ZERO:
        raise StrategyEvaluationError(
            f"Candidate '{candidate.candidate_id}' requires positive capital_required ({cap_req})."
        )
    cap_and_risk = CapitalAndRiskSummary(
        currency=candidate.strategy.currency,
        initial_margin_required=candidate.initial_margin_required,
        csp_gross_collateral=(
            candidate.csp_collateral.gross_collateral_required
            if candidate.csp_collateral is not None
            else None
        ),
        capital_required=cap_req,
        max_profit_bound=max_prof_b,
        max_profit_amount=max_prof_amt,
        max_loss_bound=max_loss_b,
        max_loss_magnitude=max_loss_mag,
        practical_gap_loss_magnitude=worst_gap_loss,
    )

    # Physical (P) joint scenario integration
    spot_f = float(context.spot_price)
    rate_f = float(context.risk_free_rate)
    atm_iv = (
        float(context.volatility_summary.atm_iv_call)
        if (
            context.volatility_summary is not None
            and context.volatility_summary.atm_iv_call is not None
            and context.volatility_summary.atm_iv_call > _ZERO
        )
        else float(sum((r.iv for r in resolved_legs), _ZERO) / Decimal(len(resolved_legs)))
    )
    lev_beta = float(evaluation_config.leverage_beta)
    v_floor_f = float(evaluation_config.vol_floor)
    v_cap_f = float(evaluation_config.vol_cap)
    h_years_f = h_days / 365.0

    origins_all = set(candidate.data_origins) | set(physical_dist.provenance_origins)
    origins_all.add(EpistemicOriginTag.DERIVED_ANALYTICS)
    is_synth_eval = (
        candidate.is_synthetic
        or physical_dist.is_synthetic
        or (EpistemicOriginTag.SYNTHETIC_TEST in origins_all)
    )
    if is_synth_eval:
        origins_all.add(EpistemicOriginTag.SYNTHETIC_TEST)

    eval_cfg_chk = compute_strategy_sha256(evaluation_config.model_dump(mode="json"))

    if physical_dist.status == EvaluationMetricStatus.UNAVAILABLE:
        costs = CostAndFrictionSummary(
            currency=candidate.strategy.currency,
            entry_gross_premium_cash_flow=entry_gross_prem_cf,
            net_initial_cash_flow=candidate.net_initial_cash_flow,
            known_entry_transaction_cost=known_open_fee,
            estimated_entry_slippage_cost=est_entry_slip,
        )
        phys_meta = ProbabilityMeasureMetadata(
            measure=ProbabilityMeasure.PHYSICAL,
            distribution_source=PhysicalDistributionSource.DEGRADED_UNAVAILABLE,
            sample_count=0,
            student_t_df=None,
            horizon_days=h_days,
            horizon_scaled_proxy=False,
            target_unit=None,
            forecast_issue_utc=None,
            provenance_origins=tuple(sorted(origins_all, key=lambda o: o.value)),
            note=physical_dist.note,
        )
        m_recs = _build_metric_records(
            currency=candidate.strategy.currency,
            physical_status=EvaluationMetricStatus.UNAVAILABLE,
            phys_ev=None,
            phys_roc=None,
            phys_pop=None,
            phys_es95=None,
            rn_proxy=risk_neutral_proxy,
            net_15x=None,
        )
        sorted_origins = tuple(sorted(origins_all, key=lambda o: o.value))
        m_chk = compute_strategy_sha256(
            {
                "cid": candidate.candidate_id,
                "ctx": context.context_checksum_sha256,
                "cfg": eval_cfg_chk,
                "h": h_days,
                "phys_src": physical_dist.source.value,
                "phys_stat": EvaluationMetricStatus.UNAVAILABLE.value,
                "baseline": baseline_val,
                "gap_loss": worst_gap_loss,
            }
        )
        return StrategyEvaluationMetrics(
            candidate_id=candidate.candidate_id,
            family=candidate.family,
            support_level=candidate.support_level,
            risk_profile=candidate.risk_profile,
            currency=candidate.strategy.currency,
            as_of_utc=context.as_of_utc,
            market_context_id=context.context_id,
            market_context_checksum_sha256=context.context_checksum_sha256,
            evaluation_config_checksum_sha256=eval_cfg_chk,
            metrics_checksum_sha256=m_chk,
            evaluation_horizon_days=h_days,
            is_terminal_expiry_evaluation=is_terminal_expiry,
            evaluation_status=EvaluationStatus.EVALUATED_WITH_WARNINGS,
            physical_status=EvaluationMetricStatus.UNAVAILABLE,
            physical_source=physical_dist.source,
            physical_metadata=phys_meta,
            risk_neutral_itm_proxy=risk_neutral_proxy.proxy_probability,
            risk_neutral_metadata=risk_neutral_proxy,
            costs=costs,
            capital_and_risk=cap_and_risk,
            theoretical_baseline_value=baseline_val,
            inception_mtm_minus_entry_pnl=inception_mtm_minus_entry,
            payoff_report=payoff_report,
            greeks=greeks,
            scenario_grid=scenario_grid,
            metric_records=m_recs,
            data_origins=sorted_origins,
            is_synthetic=is_synth_eval,
            warnings=tuple(warnings_list),
            assumptions_notes=(
                "q=0 BSM pricing/Greeks under ACT/365 continuous compounding.",
                "Physical P-measure metrics explicitly None due to unavailable distribution.",
            ),
        )

    # Active physical scenario path valuation
    m_paths = len(physical_dist.log_returns)
    net_cf_dec = candidate.net_initial_cash_flow
    net_pnls_dec: list[Decimal] = []
    mid_pnls_dec: list[Decimal] = []
    losses_dec: list[Decimal] = []
    total_exit_fee_dec = _ZERO
    total_exit_stt_dec = _ZERO
    total_exit_deliv_dec = _ZERO
    total_exit_slip_dec = _ZERO

    for r_j, eps_sig in zip(physical_dist.log_returns, physical_dist.vol_noise_stds, strict=True):
        s_j_f = spot_f * math.exp(r_j)
        s_j_dec = _float_to_decimal(s_j_f, "simulated_spot", places=8)

        theo_val_j = _ZERO
        leg_exit_fee_j = _ZERO
        leg_exit_stt_j = _ZERO
        leg_exit_deliv_j = _ZERO
        leg_exit_slip_j = _ZERO

        for rleg in resolved_legs:
            ls = rleg.leg_spec
            sign = _ONE if ls.direction == PositionDirection.LONG else Decimal("-1")
            if is_terminal_expiry:
                k_f = float(ls.strike_price)
                intr_f = (
                    max(s_j_f - k_f, 0.0)
                    if ls.option_type == OptionType.CALL
                    else max(k_f - s_j_f, 0.0)
                )
                unit_val_dec = _float_to_decimal(intr_f, "terminal_intrinsic", places=8)
                theo_val_j += sign * unit_val_dec * ls.quantity * ls.multiplier
                is_cash_long_ex = (
                    ls.direction == PositionDirection.LONG
                    and ls.settlement_type == SettlementType.CASH
                    and evaluation_config.include_long_itm_exercise_stt
                )
                is_phys_delivery = ls.settlement_type == SettlementType.PHYSICAL
                if unit_val_dec > _ZERO and (is_cash_long_ex or is_phys_delivery):
                    ex_side = (
                        OrderSide.BUY if ls.direction == PositionDirection.LONG else OrderSide.SELL
                    )
                    fee_leg, stt_leg, deliv_leg = _compute_order_fee_fast(
                        schedule=rleg.fee_schedule,
                        side=ex_side,
                        fill_price=unit_val_dec,
                        quantity=ls.quantity,
                        multiplier=ls.multiplier,
                        freeze_quantity=None,
                        freeze_policy=freeze_policy,
                        is_exercise_settlement=True,
                        settlement_spot=s_j_dec,
                        physical_delivery_fee_rate=evaluation_config.physical_delivery_fee_rate,
                        settlement_type=ls.settlement_type,
                    )
                    leg_exit_fee_j += fee_leg
                    leg_exit_stt_j += stt_leg
                    leg_exit_deliv_j += deliv_leg
            else:
                t_rem_f = max(1e-7, float(rleg.t_exp) - h_years_f)
                vol_shift = (
                    (physical_dist.sigma_fwd_mean - atm_iv)
                    if physical_dist.sigma_fwd_mean is not None
                    else 0.0
                )
                sig_j = min(
                    v_cap_f,
                    max(v_floor_f, float(rleg.iv) + vol_shift + lev_beta * r_j + eps_sig),
                )
                val_f = _bsm_option_value_float64(
                    is_call=(ls.option_type == OptionType.CALL),
                    spot=s_j_f,
                    strike=float(ls.strike_price),
                    time_to_exp=t_rem_f,
                    rate=rate_f,
                    vol=sig_j,
                )
                unit_val_dec = _float_to_decimal(val_f, "mtm_unit_value", places=8)
                theo_val_j += sign * unit_val_dec * ls.quantity * ls.multiplier
                fee_leg, slip_leg = _compute_leg_close_friction(
                    rleg=rleg,
                    unit_val=unit_val_dec,
                    freeze_policy=freeze_policy,
                    evaluation_config=evaluation_config,
                )
                leg_exit_fee_j += fee_leg
                leg_exit_slip_j += slip_leg

        # Executable net P&L vs pure mid MTM P&L (adding back entry fees/slippage)
        net_pnl_j = theo_val_j + net_cf_dec - leg_exit_fee_j - leg_exit_slip_j
        mid_pnl_j = theo_val_j + entry_gross_prem_cf + est_entry_slip
        net_pnls_dec.append(net_pnl_j)
        mid_pnls_dec.append(mid_pnl_j)
        losses_dec.append(-net_pnl_j)
        total_exit_fee_dec += leg_exit_fee_j
        total_exit_stt_dec += leg_exit_stt_j
        total_exit_deliv_dec += leg_exit_deliv_j
        total_exit_slip_dec += leg_exit_slip_j

    m_dec = Decimal(m_paths)
    exp_net_pnl = _quantize_money(sum(net_pnls_dec, _ZERO) / m_dec)
    exp_mid_ev = _quantize_money(sum(mid_pnls_dec, _ZERO) / m_dec)
    exp_exit_fee = _quantize_money(total_exit_fee_dec / m_dec)
    exp_exit_stt = _quantize_money(total_exit_stt_dec / m_dec)
    exp_exit_deliv = _quantize_money(total_exit_deliv_dec / m_dec)
    exp_exit_slip = _quantize_money(total_exit_slip_dec / m_dec)
    total_rt_cost = known_open_fee + est_entry_slip + exp_exit_fee + exp_exit_slip
    stress_15x_cost = Decimal("1.5") * total_rt_cost
    # 1.5x friction stress EV compares against mid EV minus 1.5x round-trip friction
    net_ev_15x = _quantize_money(exp_net_pnl - Decimal("0.5") * total_rt_cost)

    pop_count = sum(1 for pnl in net_pnls_dec if pnl > _ZERO)
    pop_p = (Decimal(pop_count) / m_dec).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN)
    roc = (exp_net_pnl / cap_req).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN)

    var_95_res = compute_empirical_var_es(
        losses_dec, Decimal("0.95"), EmpiricalQuantileMethod.EMPIRICAL_LOWER
    )
    var_99_res = compute_empirical_var_es(
        losses_dec, Decimal("0.99"), EmpiricalQuantileMethod.EMPIRICAL_LOWER
    )
    var_95 = max(_ZERO, _quantize_money(var_95_res.var_loss))
    es_95 = max(var_95, _quantize_money(var_95_res.expected_shortfall_loss))
    var_99 = max(var_95, _quantize_money(var_99_res.var_loss))
    es_99 = max(var_99, es_95, _quantize_money(var_99_res.expected_shortfall_loss))

    sorted_pnls = sorted(net_pnls_dec)
    p05_idx = max(0, int(0.05 * (m_paths - 1)))
    p95_idx = min(m_paths - 1, int(0.95 * (m_paths - 1)))
    uncertainty_band = _quantize_money((sorted_pnls[p95_idx] - sorted_pnls[p05_idx]) / _TWO)

    # Ensemble model disagreement P&L sensitivity (separated cleanly from predictive interval)
    disagreement_impact: Decimal | None = None
    if physical_dist.disagreement_log_returns:
        dis_pnls: list[Decimal] = []
        for r_dis in physical_dist.disagreement_log_returns:
            dis_pnls.append(
                _evaluate_single_point_net_pnl(
                    spot_f=spot_f,
                    rate_f=rate_f,
                    r_val=r_dis,
                    h_years_f=h_years_f,
                    atm_iv=atm_iv,
                    lev_beta=lev_beta,
                    v_floor_f=v_floor_f,
                    v_cap_f=v_cap_f,
                    sigma_fwd_mean=physical_dist.sigma_fwd_mean,
                    is_terminal_expiry=is_terminal_expiry,
                    resolved_legs=resolved_legs,
                    net_cf_dec=net_cf_dec,
                    freeze_policy=freeze_policy,
                    evaluation_config=evaluation_config,
                )
            )
        center_pnl = dis_pnls[-1]
        disagreement_impact = _quantize_money(
            max((p - center_pnl).copy_abs() for p in dis_pnls[:-1])
        )

    costs = CostAndFrictionSummary(
        currency=candidate.strategy.currency,
        entry_gross_premium_cash_flow=entry_gross_prem_cf,
        net_initial_cash_flow=candidate.net_initial_cash_flow,
        known_entry_transaction_cost=known_open_fee,
        estimated_entry_slippage_cost=est_entry_slip,
        expected_exit_transaction_cost=exp_exit_fee,
        expected_long_itm_exercise_stt=exp_exit_stt,
        expected_physical_delivery_fee=exp_exit_deliv,
        estimated_exit_slippage_cost=exp_exit_slip,
        expected_total_round_trip_cost=total_rt_cost,
        stress_15x_friction_cost=stress_15x_cost,
    )
    phys_meta = ProbabilityMeasureMetadata(
        measure=ProbabilityMeasure.PHYSICAL,
        distribution_source=physical_dist.source,
        sample_count=m_paths,
        student_t_df=physical_dist.student_t_df,
        horizon_days=h_days,
        horizon_scaled_proxy=physical_dist.horizon_scaled_proxy,
        target_unit=physical_dist.target_unit,
        forecast_issue_utc=physical_dist.forecast_issue_utc,
        provenance_origins=physical_dist.provenance_origins,
        note=physical_dist.note,
    )
    m_recs = _build_metric_records(
        currency=candidate.strategy.currency,
        physical_status=physical_dist.status,
        phys_ev=exp_net_pnl,
        phys_roc=roc,
        phys_pop=pop_p,
        phys_es95=es_95,
        rn_proxy=risk_neutral_proxy,
        net_15x=net_ev_15x,
    )
    eval_stat = (
        EvaluationStatus.EVALUATED_WITH_WARNINGS
        if (warnings_list or physical_dist.status == EvaluationMetricStatus.DEGRADED_PROXY)
        else EvaluationStatus.EVALUATED
    )
    sorted_origins = tuple(sorted(origins_all, key=lambda o: o.value))
    m_chk = compute_strategy_sha256(
        {
            "cid": candidate.candidate_id,
            "ctx": context.context_checksum_sha256,
            "cfg": eval_cfg_chk,
            "h": h_days,
            "phys_src": physical_dist.source.value,
            "phys_stat": physical_dist.status.value,
            "ev": exp_net_pnl,
            "pop": pop_p,
            "es95": es_95,
            "gap_loss": worst_gap_loss,
        }
    )
    return StrategyEvaluationMetrics(
        candidate_id=candidate.candidate_id,
        family=candidate.family,
        support_level=candidate.support_level,
        risk_profile=candidate.risk_profile,
        currency=candidate.strategy.currency,
        as_of_utc=context.as_of_utc,
        market_context_id=context.context_id,
        market_context_checksum_sha256=context.context_checksum_sha256,
        evaluation_config_checksum_sha256=eval_cfg_chk,
        metrics_checksum_sha256=m_chk,
        evaluation_horizon_days=h_days,
        is_terminal_expiry_evaluation=is_terminal_expiry,
        evaluation_status=eval_stat,
        physical_status=physical_dist.status,
        physical_source=physical_dist.source,
        physical_metadata=phys_meta,
        physical_expected_net_pnl=exp_net_pnl,
        physical_return_on_capital=roc,
        physical_probability_of_profit=pop_p,
        physical_var_95=var_95,
        physical_es_95=es_95,
        physical_var_99=var_99,
        physical_es_99=es_99,
        forecast_uncertainty_pnl_band=uncertainty_band,
        model_disagreement_pnl_impact=disagreement_impact,
        theoretical_mid_ev=exp_mid_ev,
        net_ev_under_15x_friction=net_ev_15x,
        risk_neutral_itm_proxy=risk_neutral_proxy.proxy_probability,
        risk_neutral_metadata=risk_neutral_proxy,
        costs=costs,
        capital_and_risk=cap_and_risk,
        theoretical_baseline_value=baseline_val,
        inception_mtm_minus_entry_pnl=inception_mtm_minus_entry,
        payoff_report=payoff_report,
        greeks=greeks,
        scenario_grid=scenario_grid,
        metric_records=m_recs,
        data_origins=sorted_origins,
        is_synthetic=is_synth_eval,
        warnings=tuple(warnings_list),
        assumptions_notes=(
            "q=0 BSM pricing/Greeks under ACT/365 continuous compounding.",
            "Physical metrics use explicit P-measure scenarios; risk_neutral_itm_proxy uses Q.",
        ),
    )


def _evaluate_single_point_net_pnl(
    *,
    spot_f: float,
    rate_f: float,
    r_val: float,
    h_years_f: float,
    atm_iv: float,
    lev_beta: float,
    v_floor_f: float,
    v_cap_f: float,
    sigma_fwd_mean: float | None,
    is_terminal_expiry: bool,
    resolved_legs: Sequence[_ResolvedLegEvalInputs],
    net_cf_dec: Decimal,
    freeze_policy: FreezeQuantityPolicy,
    evaluation_config: StrategyEvaluationConfig,
) -> Decimal:
    s_j_f = spot_f * math.exp(r_val)
    s_j_dec = _float_to_decimal(s_j_f, "disagreement_spot", places=8)
    theo = _ZERO
    exit_fees = _ZERO
    for rleg in resolved_legs:
        ls = rleg.leg_spec
        sign = _ONE if ls.direction == PositionDirection.LONG else Decimal("-1")
        if is_terminal_expiry:
            k_f = float(ls.strike_price)
            intr_f = (
                max(s_j_f - k_f, 0.0)
                if ls.option_type == OptionType.CALL
                else max(k_f - s_j_f, 0.0)
            )
            unit_val = _float_to_decimal(intr_f, "disagreement_intrinsic", places=8)
            theo += sign * unit_val * ls.quantity * ls.multiplier
            is_cash_long_ex = (
                ls.direction == PositionDirection.LONG
                and ls.settlement_type == SettlementType.CASH
                and evaluation_config.include_long_itm_exercise_stt
            )
            is_phys_delivery = ls.settlement_type == SettlementType.PHYSICAL
            if unit_val > _ZERO and (is_cash_long_ex or is_phys_delivery):
                ex_side = (
                    OrderSide.BUY if ls.direction == PositionDirection.LONG else OrderSide.SELL
                )
                f_leg, _, _ = _compute_order_fee_fast(
                    schedule=rleg.fee_schedule,
                    side=ex_side,
                    fill_price=unit_val,
                    quantity=ls.quantity,
                    multiplier=ls.multiplier,
                    freeze_quantity=None,
                    freeze_policy=freeze_policy,
                    is_exercise_settlement=True,
                    settlement_spot=s_j_dec,
                    physical_delivery_fee_rate=evaluation_config.physical_delivery_fee_rate,
                    settlement_type=ls.settlement_type,
                )
                exit_fees += f_leg
        else:
            t_rem_f = max(1e-7, float(rleg.t_exp) - h_years_f)
            vol_shift = (sigma_fwd_mean - atm_iv) if sigma_fwd_mean is not None else 0.0
            sig_j = min(v_cap_f, max(v_floor_f, float(rleg.iv) + vol_shift + lev_beta * r_val))
            val_f = _bsm_option_value_float64(
                is_call=(ls.option_type == OptionType.CALL),
                spot=s_j_f,
                strike=float(ls.strike_price),
                time_to_exp=t_rem_f,
                rate=rate_f,
                vol=sig_j,
            )
            unit_val = _float_to_decimal(val_f, "disagreement_mtm", places=8)
            theo += sign * unit_val * ls.quantity * ls.multiplier
            f_leg, slip_leg = _compute_leg_close_friction(
                rleg=rleg,
                unit_val=unit_val,
                freeze_policy=freeze_policy,
                evaluation_config=evaluation_config,
            )
            exit_fees += f_leg + slip_leg
    return theo + net_cf_dec - exit_fees


def _build_metric_records(
    *,
    currency: str,
    physical_status: EvaluationMetricStatus,
    phys_ev: Decimal | None,
    phys_roc: Decimal | None,
    phys_pop: Decimal | None,
    phys_es95: Decimal | None,
    rn_proxy: RiskNeutralBenchmarkProxy,
    net_15x: Decimal | None,
) -> Mapping[str, MeasuredMetricValue]:
    return {
        "physical_expected_net_pnl": MeasuredMetricValue(
            status=physical_status,
            value=phys_ev,
            unit=currency,
            currency=currency,
            probability_measure=ProbabilityMeasure.PHYSICAL,
        ),
        "physical_return_on_capital": MeasuredMetricValue(
            status=physical_status,
            value=phys_roc,
            unit="RATIO",
            probability_measure=ProbabilityMeasure.PHYSICAL,
        ),
        "physical_probability_of_profit": MeasuredMetricValue(
            status=physical_status,
            value=phys_pop,
            unit="PROBABILITY",
            probability_measure=ProbabilityMeasure.PHYSICAL,
        ),
        "physical_es_95": MeasuredMetricValue(
            status=physical_status,
            value=phys_es95,
            unit=currency,
            currency=currency,
            probability_measure=ProbabilityMeasure.PHYSICAL,
        ),
        "net_ev_under_15x_friction": MeasuredMetricValue(
            status=physical_status,
            value=net_15x,
            unit=currency,
            currency=currency,
            probability_measure=ProbabilityMeasure.PHYSICAL,
        ),
        "risk_neutral_itm_proxy": MeasuredMetricValue(
            status=rn_proxy.status,
            value=rn_proxy.proxy_probability,
            unit="PROBABILITY",
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            note=rn_proxy.note,
        ),
    }


def evaluate_strategy_candidate(
    candidate: StrategyCandidateSpec,
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    *,
    evaluation_config: StrategyEvaluationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
) -> StrategyEvaluationMetrics:
    """Quantitatively evaluate a single validated Stage 12.3 candidate strategy."""
    with _isolated_eval_decimal_context():
        _validate_top_level_inputs(
            context=context,
            chain_universe=chain_universe,
            evaluation_config=evaluation_config,
            fee_registry=fee_registry,
            calendar=calendar,
        )
        if not isinstance(candidate, StrategyCandidateSpec):
            raise StrategyValidationError("candidate must be a StrategyCandidateSpec instance.")
        h_days = (
            evaluation_config.evaluation_horizon_days
            if evaluation_config.evaluation_horizon_days is not None
            else candidate.evaluation_horizon_days
        )
        phys_dist = _reconstruct_physical_distribution(
            context=context,
            evaluation_config=evaluation_config,
            horizon_days=h_days,
            historical_bars=historical_bars,
        )
        return _evaluate_candidate_impl(
            candidate=candidate,
            context=context,
            chain_universe=chain_universe,
            evaluation_config=evaluation_config,
            fee_registry=fee_registry,
            physical_dist=phys_dist,
            calendar=calendar,
        )


def evaluate_strategy_candidates(
    candidates_or_result: CandidateGenerationResult | Sequence[StrategyCandidateSpec],
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    *,
    evaluation_config: StrategyEvaluationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
) -> StrategyEvaluationBatchResult:
    """Deterministically evaluate a Stage 12.3 candidate batch, isolating per-candidate failures."""
    with _isolated_eval_decimal_context():
        _validate_top_level_inputs(
            context=context,
            chain_universe=chain_universe,
            evaluation_config=evaluation_config,
            fee_registry=fee_registry,
            calendar=calendar,
        )
        if isinstance(candidates_or_result, CandidateGenerationResult):
            if (
                candidates_or_result.market_context_checksum_sha256
                != context.context_checksum_sha256
            ):
                raise StrategyDataProvenanceError(
                    "CandidateGenerationResult mismatches MarketContextSnapshot checksum."
                )
            if (
                candidates_or_result.option_chain_checksum_sha256
                != chain_universe.universe_checksum_sha256
            ):
                raise StrategyDataProvenanceError(
                    "CandidateGenerationResult mismatches ChainQuoteUniverse checksum."
                )
            if (
                candidates_or_result.operating_mode != context.operating_mode
                or candidates_or_result.as_of_utc != context.as_of_utc
            ):
                raise StrategyDataProvenanceError(
                    "CandidateGenerationResult operating_mode/as_of_utc mismatches context."
                )
            cands = candidates_or_result.candidates
            prior_rejs = list(candidates_or_result.rejections)
        elif isinstance(candidates_or_result, Sequence) and not isinstance(
            candidates_or_result, (str, bytes)
        ):
            cands = tuple(candidates_or_result)
            prior_rejs = []
        else:
            raise StrategyValidationError(
                "candidates_or_result must be CandidateGenerationResult or candidate sequence."
            )

        if len(cands) > evaluation_config.max_candidates_per_batch:
            raise StrategyResourceLimitError(
                f"Candidate batch size ({len(cands)}) exceeds max_candidates_per_batch "
                f"({evaluation_config.max_candidates_per_batch})."
            )

        dist_cache: dict[int, _PhysicalDistribution] = {}
        evaluated: list[StrategyEvaluationMetrics] = []
        seen_cids: set[str] = set()
        rejections = list(prior_rejs)

        for idx, cand in enumerate(cands):
            if not isinstance(cand, StrategyCandidateSpec):
                raise StrategyValidationError(
                    f"candidates[{idx}] must be a StrategyCandidateSpec instance."
                )
            if cand.candidate_id in seen_cids:
                rej_dup = StrategyRejectionRecord(
                    candidate_id=cand.candidate_id,
                    family=cand.family,
                    reason_code=RejectionReasonCode.DUPLICATE_CANDIDATE,
                    detail=f"Duplicate candidate_id '{cand.candidate_id}' omitted from batch.",
                )
                if evaluation_config.fail_on_invalid_candidate:
                    raise StrategyEvaluationError(rej_dup.detail)
                rejections.append(rej_dup)
                continue
            seen_cids.add(cand.candidate_id)

            h_days = (
                evaluation_config.evaluation_horizon_days
                if evaluation_config.evaluation_horizon_days is not None
                else cand.evaluation_horizon_days
            )
            phys_dist = dist_cache.get(h_days)
            if phys_dist is None:
                phys_dist = _reconstruct_physical_distribution(
                    context=context,
                    evaluation_config=evaluation_config,
                    horizon_days=h_days,
                    historical_bars=historical_bars,
                )
                dist_cache[h_days] = phys_dist

            try:
                res = _evaluate_candidate_impl(
                    candidate=cand,
                    context=context,
                    chain_universe=chain_universe,
                    evaluation_config=evaluation_config,
                    fee_registry=fee_registry,
                    physical_dist=phys_dist,
                    calendar=calendar,
                )
                evaluated.append(res)
            except OptionsLabError as exc:
                if evaluation_config.fail_on_invalid_candidate:
                    raise
                if isinstance(exc, StrategyDataProvenanceError) and (
                    context.operating_mode == OperatingMode.LIVE_ANALYTICAL
                ):
                    raise
                reason = RejectionReasonCode.INVALID_EXPIRY_HORIZON
                msg = str(exc)
                if isinstance(exc, StrategyResourceLimitError):
                    reason = RejectionReasonCode.RESOURCE_LIMIT_REACHED
                elif isinstance(exc, StrategyEligibilityError):
                    reason = (
                        RejectionReasonCode.EX_DIVIDEND_CARRY_BLOCKED
                        if "EX_DIVIDEND_CARRY_BLOCKED" in msg
                        else RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY
                    )
                elif isinstance(exc, StrategyDataProvenanceError):
                    reason = RejectionReasonCode.SYNTHETIC_DATA_BLOCKED
                elif isinstance(exc, StrategyContextError):
                    reason = RejectionReasonCode.INVALID_MARKET_CONTEXT
                elif (
                    "Fee schedule" in msg
                    or "VersionedFeeSchedule" in msg
                    or "brokerage_value" in msg
                    or "stt_exercise_rate" in msg
                    or "exchange for fee" in msg
                ):
                    reason = RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE
                elif "missing from ChainQuoteUniverse" in msg or "quote failed quality" in msg:
                    reason = RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE
                elif "mismatches MarketContextSnapshot" in msg:
                    reason = RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY
                elif "implied volatility" in msg:
                    reason = RejectionReasonCode.MISSING_CONTRACT_SPECIFICATION
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand.candidate_id,
                        family=cand.family,
                        reason_code=reason,
                        detail=msg,
                    )
                )

        ordered_evals = tuple(sorted(evaluated, key=lambda e: e.candidate_id))
        ordered_rejs = tuple(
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
        eval_cfg_chk = compute_strategy_sha256(evaluation_config.model_dump(mode="json"))
        batch_id = (
            "ceval_"
            + compute_strategy_sha256(
                {
                    "ctx": context.context_checksum_sha256,
                    "chain": chain_universe.universe_checksum_sha256,
                    "cfg": eval_cfg_chk,
                    "cids": [e.candidate_id for e in ordered_evals],
                }
            )[:16]
        )
        origins_all = set(context.provenance.data_origins) | {
            o for e in ordered_evals for o in e.data_origins
        }
        is_synth = context.provenance.is_synthetic or any(e.is_synthetic for e in ordered_evals)
        if is_synth:
            origins_all.add(EpistemicOriginTag.SYNTHETIC_TEST)
        sorted_origins = tuple(sorted(origins_all, key=lambda o: o.value))
        batch_chk = compute_strategy_sha256(
            {
                "batch_id": batch_id,
                "evals": [e.metrics_checksum_sha256 for e in ordered_evals],
                "rejs": [(r.candidate_id, r.reason_code.value, r.detail) for r in ordered_rejs],
            }
        )
        return StrategyEvaluationBatchResult(
            batch_id=batch_id,
            as_of_utc=context.as_of_utc,
            operating_mode=context.operating_mode,
            market_context_id=context.context_id,
            market_context_checksum_sha256=context.context_checksum_sha256,
            evaluation_config_checksum_sha256=eval_cfg_chk,
            batch_checksum_sha256=batch_chk,
            evaluated=ordered_evals,
            rejections=ordered_rejs,
            evaluated_count=len(ordered_evals),
            rejection_count=len(ordered_rejs),
            data_origins=sorted_origins,
            is_synthetic=is_synth,
        )

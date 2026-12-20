"""Core enumerations for the OptionsLab domain and configuration layers."""

from __future__ import annotations

from enum import StrEnum


class AssetCategory(StrEnum):
    """Classification of underlying financial assets."""

    EQUITY = "EQUITY"
    INDEX = "INDEX"
    ETF = "ETF"
    FUTURE = "FUTURE"
    FX = "FX"
    COMMODITY = "COMMODITY"


class OptionType(StrEnum):
    """Option contract payoff right (Call or Put)."""

    CALL = "CALL"
    PUT = "PUT"


class ExerciseStyle(StrEnum):
    """Option contract exercise style."""

    EUROPEAN = "EUROPEAN"
    AMERICAN = "AMERICAN"
    BERMUDAN = "BERMUDAN"


class SettlementType(StrEnum):
    """Option settlement convention at exercise or expiration."""

    PHYSICAL = "PHYSICAL"
    CASH = "CASH"


class PositionDirection(StrEnum):
    """Directional exposure of an option position or strategy leg."""

    LONG = "LONG"
    SHORT = "SHORT"


class Moneyness(StrEnum):
    """Option moneyness classification relative to an underlying price."""

    ITM = "ITM"
    ATM = "ATM"
    OTM = "OTM"


class BoundStatus(StrEnum):
    """Classification of whether a profit or loss extremum is finite or unlimited."""

    FINITE = "FINITE"
    UNLIMITED = "UNLIMITED"


class BreakEvenStatus(StrEnum):
    """Classification of the break-even underlying price set at expiration."""

    UNIQUE = "UNIQUE"
    RANGE = "RANGE"
    UNREACHABLE = "UNREACHABLE"


class BreakEvenStructureKind(StrEnum):
    """Classification of an individual connected break-even root segment."""

    POINT = "POINT"
    INTERVAL = "INTERVAL"


class StrategyBreakEvenStatus(StrEnum):
    """Classification of a multi-leg strategy's break-even root structure at expiration."""

    NONE = "NONE"
    SINGLE_POINT = "SINGLE_POINT"
    MULTIPLE_POINTS = "MULTIPLE_POINTS"
    INTERVAL = "INTERVAL"


class GridGenerationMode(StrEnum):
    """Mode used to construct an underlying-price scenario grid."""

    AUTO = "AUTO"
    CUSTOM = "CUSTOM"
    EXPLICIT = "EXPLICIT"


class DataQualityStatus(StrEnum):
    """Quality classification for ingested or observed market quotes."""

    VALID = "VALID"
    STALE = "STALE"
    INDICATIVE = "INDICATIVE"
    PARTIAL = "PARTIAL"
    SUSPECT = "SUSPECT"


class QuotePriceSource(StrEnum):
    """Price field or explicit source used to value an observed option quote."""

    MID = "MID"
    BID = "BID"
    ASK = "ASK"
    LAST = "LAST"
    EXPLICIT = "EXPLICIT"


class CalculationType(StrEnum):
    """Category of quantitative calculation performed by the analytics engine."""

    PAYOFF = "PAYOFF"
    THEORETICAL_PRICE = "THEORETICAL_PRICE"
    GREEKS = "GREEKS"
    IMPLIED_VOLATILITY = "IMPLIED_VOLATILITY"
    HISTORICAL_VOLATILITY = "HISTORICAL_VOLATILITY"
    STRATEGY_ANALYSIS = "STRATEGY_ANALYSIS"
    MONTE_CARLO = "MONTE_CARLO"
    RISK_METRICS = "RISK_METRICS"


class CalculationStatus(StrEnum):
    """Outcome state of a quantitative calculation."""

    SUCCESS = "SUCCESS"
    WARNING = "WARNING"
    FAILED = "FAILED"


class Environment(StrEnum):
    """Runtime execution environment classification."""

    LOCAL = "local"
    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(StrEnum):
    """Supported application logging severity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class BarInterval(StrEnum):
    """Supported historical OHLCV bar intervals."""

    ONE_MINUTE = "1m"
    FIVE_MINUTES = "5m"
    FIFTEEN_MINUTES = "15m"
    ONE_HOUR = "1h"
    ONE_DAY = "1d"
    ONE_WEEK = "1wk"
    ONE_MONTH = "1mo"


class TradingSessionStatus(StrEnum):
    """Market trading session state at quote or snapshot observation time."""

    REGULAR = "REGULAR"
    PRE_MARKET = "PRE_MARKET"
    POST_MARKET = "POST_MARKET"
    CLOSED = "CLOSED"
    HALTED = "HALTED"
    UNKNOWN = "UNKNOWN"


class DataLatencyClass(StrEnum):
    """Latency and timeliness classification of observed market data."""

    REAL_TIME = "REAL_TIME"
    DELAYED = "DELAYED"
    END_OF_DAY = "END_OF_DAY"
    HISTORICAL = "HISTORICAL"


class RiskMeasure(StrEnum):
    """Supported quantitative risk and exposure measure identifiers."""

    VALUE_AT_RISK = "VALUE_AT_RISK"
    EXPECTED_SHORTFALL = "EXPECTED_SHORTFALL"
    STRESS_LOSS = "STRESS_LOSS"
    GREEK_EXPOSURE = "GREEK_EXPOSURE"


class RiskMethodology(StrEnum):
    """Quantitative methodology used for risk or Greek calculation."""

    ANALYTICAL_GREEKS = "ANALYTICAL_GREEKS"
    HISTORICAL_SIMULATION = "HISTORICAL_SIMULATION"
    PARAMETRIC_DELTA_NORMAL = "PARAMETRIC_DELTA_NORMAL"
    PARAMETRIC_DELTA_GAMMA = "PARAMETRIC_DELTA_GAMMA"
    MONTE_CARLO = "MONTE_CARLO"
    SCENARIO_REVALUATION = "SCENARIO_REVALUATION"


class HorizonDayCount(StrEnum):
    """Day-count convention used to annualize risk return horizons."""

    ACT_365 = "ACT_365"
    TRADING_252 = "TRADING_252"


class ScenarioFactor(StrEnum):
    """Market or contract risk factor perturbed during scenario analysis."""

    SPOT = "SPOT"
    VOLATILITY = "VOLATILITY"
    TIME = "TIME"
    RISK_FREE_RATE = "RISK_FREE_RATE"


class GreekExposureType(StrEnum):
    """Canonical first- and second-order option sensitivity identifiers."""

    DELTA = "DELTA"
    GAMMA = "GAMMA"
    THETA = "THETA"
    VEGA = "VEGA"
    RHO = "RHO"


class ProbabilityMeasure(StrEnum):
    """Probability measure governing stochastic drift in simulation models."""

    PHYSICAL = "PHYSICAL"
    RISK_NEUTRAL = "RISK_NEUTRAL"


class EmpiricalQuantileMethod(StrEnum):
    """Empirical sample quantile definition paired with discrete Expected Shortfall."""

    EMPIRICAL_LOWER = "EMPIRICAL_LOWER"
    LINEAR_TYPE_7 = "LINEAR_TYPE_7"


class RiskEstimationFlag(StrEnum):
    """Diagnostic estimation and data-quality flags attached to risk outputs."""

    INSUFFICIENT_TAIL_OBSERVATIONS = "INSUFFICIENT_TAIL_OBSERVATIONS"
    OVERLAPPING_HORIZON_RETURNS = "OVERLAPPING_HORIZON_RETURNS"
    STALE_INPUT_ALLOWED = "STALE_INPUT_ALLOWED"
    ZERO_DELTA_GAMMA_WARNING = "ZERO_DELTA_GAMMA_WARNING"
    NON_UNIFORM_EXPIRATION = "NON_UNIFORM_EXPIRATION"
    NON_UNIFORM_MULTIPLIER = "NON_UNIFORM_MULTIPLIER"
    PHYSICAL_DRIFT_ASSUMED_ZERO = "PHYSICAL_DRIFT_ASSUMED_ZERO"
    AT_EXPIRATION_BOUNDARY = "AT_EXPIRATION_BOUNDARY"
    HETEROGENEOUS_VOLATILITY_SHOCK = "HETEROGENEOUS_VOLATILITY_SHOCK"
    TAYLOR_CROSS_TERMS_OMITTED = "TAYLOR_CROSS_TERMS_OMITTED"
    PARABOLA_EXTRAPOLATION_WARNING = "PARABOLA_EXTRAPOLATION_WARNING"
    CROSS_TIMEZONE_ALIGNMENT = "CROSS_TIMEZONE_ALIGNMENT"
    SINGULAR_COVARIANCE_MATRIX = "SINGULAR_COVARIANCE_MATRIX"
    HIGH_CONDITION_NUMBER_COVARIANCE = "HIGH_CONDITION_NUMBER_COVARIANCE"
    PSD_PROJECTION_APPLIED = "PSD_PROJECTION_APPLIED"
    FX_CROSS_TERM_OMITTED = "FX_CROSS_TERM_OMITTED"
    NON_LINEAR_GAMMA_OMITTED = "NON_LINEAR_GAMMA_OMITTED"
    NON_EXACT_EMPIRICAL_VAR_ALLOCATION = "NON_EXACT_EMPIRICAL_VAR_ALLOCATION"


class MultiPeriodReturnMode(StrEnum):
    """Multi-period return aggregation convention for historical VaR simulation."""

    NON_OVERLAPPING = "NON_OVERLAPPING"
    ROLLING_OVERLAPPING = "ROLLING_OVERLAPPING"


class ShockMode(StrEnum):
    """Unit interpretation mode for spot and volatility scenario shocks."""

    ABSOLUTE = "ABSOLUTE"
    RELATIVE = "RELATIVE"


class RateShockUnit(StrEnum):
    """Explicit unit convention for interest-rate scenario shifts."""

    DECIMAL = "DECIMAL"
    BASIS_POINTS = "BASIS_POINTS"


class PortfolioPositionStatus(StrEnum):
    """Lifecycle status of an option holding tracked within a multi-asset portfolio."""

    OPEN = "OPEN"
    CLOSING = "CLOSING"
    EXPIRED = "EXPIRED"
    EXERCISED = "EXERCISED"
    ASSIGNED = "ASSIGNED"
    CLOSED = "CLOSED"


class PortfolioComponentKind(StrEnum):
    """Granularity level for portfolio exposure and risk attribution entries."""

    POSITION = "POSITION"
    STRATEGY = "STRATEGY"
    ASSET = "ASSET"
    CURRENCY = "CURRENCY"
    RISK_FACTOR = "RISK_FACTOR"


class PortfolioScenarioKind(StrEnum):
    """Classification distinguishing probabilistic estimates from deterministic stress runs."""

    DETERMINISTIC_SHOCK = "DETERMINISTIC_SHOCK"
    HYPOTHETICAL_STRESS = "HYPOTHETICAL_STRESS"
    HISTORICAL_CRISIS_REPLAY = "HISTORICAL_CRISIS_REPLAY"


class RiskFactorType(StrEnum):
    """Canonical multi-asset risk-factor classification for portfolio factor covariance."""

    SPOT_LOG_RETURN = "SPOT_LOG_RETURN"
    IMPLIED_VOL_CHANGE = "IMPLIED_VOL_CHANGE"
    INTEREST_RATE_CHANGE = "INTEREST_RATE_CHANGE"
    FX_LOG_RETURN = "FX_LOG_RETURN"


class AlignmentPolicy(StrEnum):
    """Temporal alignment policy for multi-asset risk-factor observation histories."""

    EXACT_UTC_TIMESTAMP_INTERSECTION = "EXACT_UTC_TIMESTAMP_INTERSECTION"
    TRADING_DATE_CUTOFF = "TRADING_DATE_CUTOFF"


class CovarianceEstimatorKind(StrEnum):
    """Variance/covariance estimation weighting methodology across aligned factor returns."""

    SAMPLE_UNBIASED = "SAMPLE_UNBIASED"
    SAMPLE_MLE = "SAMPLE_MLE"
    EWMA = "EWMA"


class OptionMarkBasis(StrEnum):
    """Basis used to determine an active option position's current market value mark."""

    THEORETICAL_BSM = "THEORETICAL_BSM"
    EXPIRY_SETTLEMENT = "EXPIRY_SETTLEMENT"
    OBSERVED_MARKET_QUOTE = "OBSERVED_MARKET_QUOTE"


class PortfolioValuationMethod(StrEnum):
    """Revaluation methodology applied to deterministic multi-asset portfolio scenarios."""

    FULL_REVALUATION = "FULL_REVALUATION"
    APPROXIMATE_TAYLOR = "APPROXIMATE_TAYLOR"


class StressScenarioCategory(StrEnum):
    """Taxonomy distinguishing historical replay, hypothetical, combined, and reverse stress."""

    HISTORICAL = "HISTORICAL"
    HYPOTHETICAL = "HYPOTHETICAL"
    COMBINED = "COMBINED"
    REVERSE_STRESS = "REVERSE_STRESS"


class HistoricalReplayCoverage(StrEnum):
    """Factor-completeness classification for historical crisis shock replay scenarios."""

    FULL_FACTOR_REPLAY = "FULL_FACTOR_REPLAY"
    PARTIAL_FACTOR_REPLAY = "PARTIAL_FACTOR_REPLAY"


class ReverseStressStatus(StrEnum):
    """Deterministic convergence classification for bounded reverse stress searches."""

    CONVERGED = "CONVERGED"
    BOUNDARY_REACHED = "BOUNDARY_REACHED"
    MULTIPLE_SOLUTIONS = "MULTIPLE_SOLUTIONS"
    FAILED_TO_CONVERGE = "FAILED_TO_CONVERGE"

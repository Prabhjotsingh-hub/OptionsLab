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

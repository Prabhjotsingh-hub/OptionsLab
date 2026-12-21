"""Historical market-data domain models, NSE calendars, causality & quality validation."""

from __future__ import annotations

from market_data.historical._common import (
    MAX_BATCH_OBSERVATIONS,
    MAX_CALENDAR_DAYS,
    MAX_CALENDAR_OVERRIDES,
    MAX_CHAIN_QUOTES_PER_SNAPSHOT,
    MAX_DECIMAL_ABS_EXPONENT,
    MAX_DECIMAL_SIGNIFICAND_DIGITS,
    MAX_EXPIRY_RULES,
    MAX_IDENTIFIER_LENGTH,
    MAX_STRIKE_LADDER_SIZE,
    MAX_TEXT_LENGTH,
    MAX_VERSION_CHAIN_LENGTH,
)
from market_data.historical.calendars import (
    CalendarDayOverride,
    ExchangeSessionWindow,
    ExpiryScheduleRule,
    HistoricalExchangeCalendar,
    build_nse_default_session_calendar,
)
from market_data.historical.contracts import (
    HistoricalOptionContract,
    HistoricalStrikeLadderSnapshot,
)
from market_data.historical.enums import (
    CorporateActionType,
    DataOrigin,
    ExpiryCadence,
    HistoricalDataGrade,
    HistoricalValidationCode,
    ValidationSeverity,
)
from market_data.historical.exceptions import (
    HistoricalCausalityError,
    HistoricalDataError,
    HistoricalDataQualityError,
    HistoricalResourceLimitError,
    HistoricalValidationError,
)
from market_data.historical.instruments import (
    CorporateActionRecord,
    HistoricalInstrumentVersion,
    InstrumentRevisionLink,
)
from market_data.historical.quality import (
    BatchValidationReport,
    HistoricalQualityAssessment,
    HistoricalValidationFinding,
    QualityPolicyConfig,
)
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.historical.validation import (
    assert_causally_visible,
    assess_option_quote_quality,
    assess_price_bar_quality,
    detect_duplicate_quotes,
    is_causally_visible,
    validate_instrument_lifecycle_chain,
    validate_option_quote_batch,
    validate_raw_quote_payload,
)

__all__ = [
    "MAX_BATCH_OBSERVATIONS",
    "MAX_CALENDAR_DAYS",
    "MAX_CALENDAR_OVERRIDES",
    "MAX_CHAIN_QUOTES_PER_SNAPSHOT",
    "MAX_DECIMAL_ABS_EXPONENT",
    "MAX_DECIMAL_SIGNIFICAND_DIGITS",
    "MAX_EXPIRY_RULES",
    "MAX_IDENTIFIER_LENGTH",
    "MAX_STRIKE_LADDER_SIZE",
    "MAX_TEXT_LENGTH",
    "MAX_VERSION_CHAIN_LENGTH",
    "BatchValidationReport",
    "CalendarDayOverride",
    "CorporateActionRecord",
    "CorporateActionType",
    "DataOrigin",
    "ExchangeSessionWindow",
    "ExpiryCadence",
    "ExpiryScheduleRule",
    "HistoricalCausalityError",
    "HistoricalDataError",
    "HistoricalDataGrade",
    "HistoricalDataProvenance",
    "HistoricalDataQualityError",
    "HistoricalExchangeCalendar",
    "HistoricalInstrumentVersion",
    "HistoricalOptionChainSnapshot",
    "HistoricalOptionContract",
    "HistoricalOptionQuote",
    "HistoricalPriceBar",
    "HistoricalQualityAssessment",
    "HistoricalResourceLimitError",
    "HistoricalStrikeLadderSnapshot",
    "HistoricalUnderlyingObservation",
    "HistoricalValidationCode",
    "HistoricalValidationError",
    "HistoricalValidationFinding",
    "InstrumentRevisionLink",
    "QualityPolicyConfig",
    "ValidationSeverity",
    "assert_causally_visible",
    "assess_option_quote_quality",
    "assess_price_bar_quality",
    "build_nse_default_session_calendar",
    "detect_duplicate_quotes",
    "is_causally_visible",
    "validate_instrument_lifecycle_chain",
    "validate_option_quote_batch",
    "validate_raw_quote_payload",
]

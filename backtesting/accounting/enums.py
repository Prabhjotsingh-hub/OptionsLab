"""Enumerations for Phase 10.6 four-ledger accounting, margin, and expiry settlement."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "AccountingEventKind",
    "CashEntryKind",
    "LotMatchingMethod",
    "LotStatus",
    "MarginBreachPolicy",
    "MarginBreachState",
    "MarginModelKind",
    "MarkFreshnessStatus",
    "MarkPriceBasis",
    "MissingMarkPolicy",
    "OverClosePolicy",
    "PhysicalExpirySettlementMode",
    "ReconciliationPairKind",
    "ReconciliationSeverity",
    "SettlementOutcomeKind",
    "TradeKind",
]


class LotMatchingMethod(StrEnum):
    """Supported tax/trade lot matching conventions."""

    FIFO = "FIFO"
    SPECIFIC_LOT = "SPECIFIC_LOT"


class OverClosePolicy(StrEnum):
    """Policy when an exit fill quantity exceeds open opposite-direction quantity."""

    SPLIT_INTO_REVERSAL = "SPLIT_INTO_REVERSAL"
    REJECT_OVERCLOSE = "REJECT_OVERCLOSE"


class LotStatus(StrEnum):
    """Lifecycle status of an option trade lot."""

    OPEN = "OPEN"
    PARTIALLY_CLOSED = "PARTIALLY_CLOSED"
    CLOSED = "CLOSED"
    EXPIRED = "EXPIRED"
    EXERCISED = "EXERCISED"
    ASSIGNED = "ASSIGNED"


class TradeKind(StrEnum):
    """Classification of entries recorded in the Trade Ledger."""

    OPEN = "OPEN"
    CLOSE = "CLOSE"
    REVERSAL_OPEN = "REVERSAL_OPEN"
    EXPIRY_SETTLEMENT = "EXPIRY_SETTLEMENT"


class CashEntryKind(StrEnum):
    """Append-only cash movement types strictly separate from unrealized valuation changes."""

    INITIAL_CAPITAL_DEPOSIT = "INITIAL_CAPITAL_DEPOSIT"
    CAPITAL_WITHDRAWAL = "CAPITAL_WITHDRAWAL"
    OPTION_PREMIUM_PAID = "OPTION_PREMIUM_PAID"
    OPTION_PREMIUM_RECEIVED = "OPTION_PREMIUM_RECEIVED"
    TRANSACTION_FEE_AND_TAX = "TRANSACTION_FEE_AND_TAX"
    EXPIRY_CASH_SETTLEMENT = "EXPIRY_CASH_SETTLEMENT"
    PHYSICAL_DELIVERY_DEBIT_OR_CREDIT = "PHYSICAL_DELIVERY_DEBIT_OR_CREDIT"
    CORPORATE_ACTION_CASH_IN_LIEU = "CORPORATE_ACTION_CASH_IN_LIEU"
    MARGIN_INTEREST_OR_FUNDING = "MARGIN_INTEREST_OR_FUNDING"
    FORCED_LIQUIDATION_FEE_OR_ADJUSTMENT = "FORCED_LIQUIDATION_FEE_OR_ADJUSTMENT"


class MarkPriceBasis(StrEnum):
    """Explicit valuation provenance distinguishing market, settlement, and theoretical marks."""

    OBSERVED_MID = "OBSERVED_MID"
    OBSERVED_BID_ASK_CONSERVATIVE = "OBSERVED_BID_ASK_CONSERVATIVE"
    EXCHANGE_SETTLEMENT = "EXCHANGE_SETTLEMENT"
    LAST_OBSERVED_CARRIED = "LAST_OBSERVED_CARRIED"
    THEORETICAL_BSM = "THEORETICAL_BSM"
    ESTIMATED_MARK = "ESTIMATED_MARK"
    UNAVAILABLE = "UNAVAILABLE"


class MarkFreshnessStatus(StrEnum):
    """Timeliness classification for position valuation marks."""

    CURRENT = "CURRENT"
    STALE_WITHIN_TOLERANCE = "STALE_WITHIN_TOLERANCE"
    MISSING = "MISSING"


class MissingMarkPolicy(StrEnum):
    """Policy when no fresh market or model mark exists for an open option position."""

    FAIL_STRICT = "FAIL_STRICT"
    CARRY_STALE_FLAGGED = "CARRY_STALE_FLAGGED"
    EXCLUDE_UNVALUED_POSITION = "EXCLUDE_UNVALUED_POSITION"


class PhysicalExpirySettlementMode(StrEnum):
    """Phase 10.1 policy for handling physically settled ITM single-stock options at expiry."""

    AUTO_SQUARE_OFF_PRE_EXPIRY = "AUTO_SQUARE_OFF_PRE_EXPIRY"
    PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT = "PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT"


class SettlementOutcomeKind(StrEnum):
    """Audit outcome recorded by the options expiry & settlement processor."""

    EXPIRED_WORTHLESS = "EXPIRED_WORTHLESS"
    CASH_SETTLED_EXERCISED = "CASH_SETTLED_EXERCISED"
    CASH_SETTLED_ASSIGNED = "CASH_SETTLED_ASSIGNED"
    AUTO_SQUARED_OFF_PRE_EXPIRY = "AUTO_SQUARED_OFF_PRE_EXPIRY"
    PHYSICAL_DELIVERY_T1_LIQUIDATED = "PHYSICAL_DELIVERY_T1_LIQUIDATED"
    UNSETTLED_MISSING_PRICE = "UNSETTLED_MISSING_PRICE"


class MarginModelKind(StrEnum):
    """Explicit configurable margin framework classification."""

    CONFIGURED_RESEARCH_SHORT_NOTIONAL = "CONFIGURED_RESEARCH_SHORT_NOTIONAL"
    DEFINED_RISK_SPREAD_CAP = "DEFINED_RISK_SPREAD_CAP"
    PHASE9_STRESS_SCENARIO_MARGIN = "PHASE9_STRESS_SCENARIO_MARGIN"


class MarginBreachState(StrEnum):
    """Explicit escalating account risk & margin status states."""

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    BREACH = "BREACH"
    RESTRICTED = "RESTRICTED"
    LIQUIDATION_REQUIRED = "LIQUIDATION_REQUIRED"
    BANKRUPT_STOP_OUT = "BANKRUPT_STOP_OUT"


class MarginBreachPolicy(StrEnum):
    """Configured engine behavior when margin utilization breaches thresholds."""

    LOG_DEFICIT_ONLY = "LOG_DEFICIT_ONLY"
    RESTRICT_NEW_POSITIONS = "RESTRICT_NEW_POSITIONS"
    AUTO_LIQUIDATE_NEXT_BAR = "AUTO_LIQUIDATE_NEXT_BAR"
    BANKRUPT_STOP_OUT_HALT = "BANKRUPT_STOP_OUT_HALT"


class ReconciliationSeverity(StrEnum):
    """Severity of cross-ledger reconciliation discrepancies."""

    ERROR = "ERROR"
    WARNING = "WARNING"


class ReconciliationPairKind(StrEnum):
    """The six mandatory cross-ledger audit pairs."""

    FILL_TO_TRADE = "FILL_TO_TRADE"
    TRADE_TO_POSITION = "TRADE_TO_POSITION"
    POSITION_TO_CASH = "POSITION_TO_CASH"
    CASH_TO_FEE = "CASH_TO_FEE"
    MARGIN_TO_POSITION = "MARGIN_TO_POSITION"
    EXPIRY_TO_POSITION = "EXPIRY_TO_POSITION"


class AccountingEventKind(StrEnum):
    """Append-only persisted accounting event classifications."""

    ACCOUNT_INITIALIZED = "ACCOUNT_INITIALIZED"
    ORDER_REPORT_RECORDED = "ORDER_REPORT_RECORDED"
    CASH_FLOW_POSTED = "CASH_FLOW_POSTED"
    FUNDING_ACCRUED = "FUNDING_ACCRUED"
    MARK_TO_MARKET_RECORDED = "MARK_TO_MARKET_RECORDED"
    MARGIN_EVALUATED = "MARGIN_EVALUATED"
    EXPIRY_SETTLED = "EXPIRY_SETTLED"
    FORCED_LIQUIDATION = "FORCED_LIQUIDATION"

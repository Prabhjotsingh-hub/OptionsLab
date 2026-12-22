"""Typed exception hierarchy for Phase 10.6 four-ledger accounting & settlement."""

from __future__ import annotations

from backtesting.events.exceptions import (
    BacktestError,
    BacktestResourceLimitError,
    BacktestValidationError,
)

__all__ = [
    "AccountingError",
    "AccountingInvariantError",
    "AccountingPersistenceError",
    "AccountingResourceLimitError",
    "AccountingValidationError",
    "InsufficientCashOrMarginError",
    "LotMatchingError",
    "ReconciliationMismatchError",
    "SettlementError",
]


class AccountingError(BacktestError):
    """Base exception for four-ledger accounting, margin, and expiry settlement."""


class AccountingValidationError(BacktestValidationError, AccountingError):
    """Raised when accounting inputs, dates, or domain constraints fail validation."""


class AccountingResourceLimitError(BacktestResourceLimitError, AccountingError):
    """Raised when ledger record, lot, mark, or schedule limits are exceeded."""


class AccountingInvariantError(AccountingError):
    """Raised when duplicate fills, post-expiry trading, or cash/equity invariants fail."""


class LotMatchingError(AccountingError):
    """Raised on illegal over-closing, specific-lot mismatches, or contract conflicts."""


class InsufficientCashOrMarginError(AccountingError):
    """Raised when account cash, collateral, or insolvency guards block execution."""


class SettlementError(AccountingError):
    """Raised on missing/causal settlement inputs, invalid expiry state, or contract error."""


class ReconciliationMismatchError(AccountingError):
    """Raised on strict cross-ledger reconciliation failure."""


class AccountingPersistenceError(AccountingError):
    """Raised on corrupt accounting journal lines, checksum mismatches, or I/O failure."""

"""Domain and application exception hierarchy for OptionsLab."""

from __future__ import annotations


class OptionsLabError(Exception):
    """Base exception for all OptionsLab errors."""


class DomainError(OptionsLabError):
    """Base exception for financial domain errors and invariant violations."""


class DomainValidationError(DomainError, ValueError):
    """Raised when a domain entity or value object violates domain constraints.

    Inherits from both `DomainError` and `ValueError` so direct callers can catch
    typed domain exceptions while Pydantic v2 validators seamlessly aggregate them
    into `pydantic.ValidationError` instances.
    """


class CurrencyMismatchError(DomainValidationError):
    """Raised when monetary entities or strategy legs have inconsistent currencies."""


class StrategyConsistencyError(DomainValidationError):
    """Raised when a multi-leg strategy violates cross-leg domain invariants."""


class QuoteConsistencyError(DomainValidationError):
    """Raised when a market quote violates price or market data invariants."""


class PayoffCalculationError(DomainError):
    """Base exception for errors during option expiry payoff or P&L evaluation."""


class UnsupportedContractError(DomainValidationError, PayoffCalculationError):
    """Raised when an option contract uses an unsupported feature (e.g., non-European exercise)."""


class PricingCalculationError(DomainError):
    """Raised when theoretical pricing encounters numerical overflow or domain failure."""


class ConfigurationError(OptionsLabError):
    """Raised when application settings or environment configuration are invalid."""

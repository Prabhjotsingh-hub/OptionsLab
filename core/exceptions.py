"""Domain and application exception hierarchy for OptionsLab."""

from __future__ import annotations

from decimal import Decimal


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


class RiskError(DomainError):
    """Base exception for risk analysis, scenario evaluation, and strategy Greeks errors."""


class RiskValidationError(DomainValidationError, RiskError):
    """Raised when risk-domain models, horizons, confidence levels, or inputs are invalid."""


class UnsupportedRiskMethodologyError(RiskError):
    """Raised when a requested risk methodology or probability measure is unsupported."""


class RiskConsistencyError(RiskValidationError, StrategyConsistencyError):
    """Raised when strategy legs, market contexts, or risk summaries are inconsistent."""


class MissingRiskMarketDataError(RiskValidationError):
    """Raised when required market inputs for risk or Greek evaluation are absent."""


class RiskResourceLimitError(RiskError):
    """Raised when a risk calculation input or structure exceeds configured safety bounds."""


class RiskCalculationError(RiskError):
    """Raised when risk calculations encounter numerical overflow, underflow, or domain errors."""


class PortfolioValidationError(RiskValidationError):
    """Raised when portfolio inputs, FX quotes, cash entries, or lifecycle fields are invalid."""


class PortfolioOwnershipError(RiskConsistencyError):
    """Raised on duplicate ownership, double-counted legs, or strategy bijection violations."""


class PortfolioConsistencyError(RiskConsistencyError):
    """Raised when cross-field portfolio valuation, scenario, or asset invariants fail."""


class PortfolioResourceLimitError(RiskResourceLimitError):
    """Raised when portfolio entities exceed configured computational safety limits."""


class ConfigurationError(OptionsLabError):
    """Raised when application settings or environment configuration are invalid."""


class MarketDataError(OptionsLabError):
    """Base exception for market data provider, normalization, and retrieval failures."""


class ProviderAuthenticationError(MarketDataError):
    """Raised when a market data provider rejects credentials or authorization."""


class ProviderRateLimitError(MarketDataError):
    """Raised when a market data provider rejects a request due to rate limiting."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: Decimal | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class ProviderTimeoutError(MarketDataError):
    """Raised when a market data provider request exceeds its configured timeout."""


class ProviderUnavailableError(MarketDataError):
    """Raised when a market data provider service is unreachable or unavailable."""


class SymbolNotFoundError(MarketDataError):
    """Raised when an underlying symbol or option contract is not found by a provider."""


class ProviderDataNormalizationError(MarketDataError):
    """Raised when raw external provider payloads cannot be normalized into domain models."""

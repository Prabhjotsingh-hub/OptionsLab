"""Deterministic fixture-driven mock market-data provider for offline testing."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal

from core.enums import AssetCategory, BarInterval
from core.exceptions import (
    DomainValidationError,
    ProviderUnavailableError,
    SymbolNotFoundError,
)
from core.models.asset import UnderlyingAsset
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OptionChainSnapshot,
    ProviderCapabilities,
    ProviderHealthStatus,
    UnderlyingQuote,
)
from core.validators import (
    normalize_trading_symbol,
    validate_non_blank_text,
    validate_strict_date,
    validate_utc_timestamp,
)

_DEFAULT_CHECKED_AT = datetime(2026, 6, 18, 16, 0, tzinfo=UTC)


def _default_mock_capabilities(provider_id: str) -> ProviderCapabilities:
    return ProviderCapabilities(
        provider_id=provider_id,
        display_name="Mock Market Data Provider",
        supported_asset_categories=(AssetCategory.EQUITY, AssetCategory.ETF, AssetCategory.INDEX),
        supports_historical_ohlcv=True,
        supports_underlying_quotes=True,
        supports_option_chains=True,
        supports_real_time=True,
        provides_delayed_quotes=True,
        typical_delay_seconds=900,
        supported_intervals=tuple(BarInterval),
        requires_api_key=False,
        max_requests_per_minute=None,
    )


def _validate_outcome_sequence(
    method_name: object,
    outcomes: object,
) -> tuple[str, deque[Exception | None]]:
    """Validate a scripted method outcome sequence without mutating provider state."""
    cleaned = validate_non_blank_text(method_name, "method_name")
    if isinstance(outcomes, (str, bytes)) or not isinstance(outcomes, Sequence):
        raise DomainValidationError(
            f"scripted_outcomes['{cleaned}'] must be a sequence of Exception or None."
        )
    validated: list[Exception | None] = []
    for idx, item in enumerate(outcomes):
        if item is not None and not isinstance(item, Exception):
            raise DomainValidationError(
                f"scripted_outcomes['{cleaned}'][{idx}] must be an Exception instance or None."
            )
        validated.append(item)
    return cleaned, deque(validated)


class MockMarketDataProvider:
    """Deterministic, network-free MarketDataProvider backed by immutable fixtures."""

    def __init__(
        self,
        *,
        provider_id: str = "mock-provider",
        capabilities: ProviderCapabilities | None = None,
        health_status: ProviderHealthStatus | None = None,
        assets: Mapping[str, UnderlyingAsset] | None = None,
        ohlcv_series: Mapping[tuple[str, BarInterval], HistoricalOHLCVSeries] | None = None,
        underlying_quotes: Mapping[str, UnderlyingQuote] | None = None,
        option_chains: Mapping[tuple[str, date | None], OptionChainSnapshot] | None = None,
        scripted_outcomes: Mapping[str, Sequence[Exception | None]] | None = None,
    ) -> None:
        self._provider_id = validate_non_blank_text(provider_id, "provider_id")
        if capabilities is not None:
            if not isinstance(capabilities, ProviderCapabilities):
                raise DomainValidationError("capabilities must be a ProviderCapabilities instance.")
            if capabilities.provider_id != self._provider_id:
                raise DomainValidationError(
                    f"capabilities.provider_id '{capabilities.provider_id}' does not match "
                    f"provider_id '{self._provider_id}'."
                )
            self._capabilities = capabilities
        else:
            self._capabilities = _default_mock_capabilities(self._provider_id)

        if health_status is not None:
            if not isinstance(health_status, ProviderHealthStatus):
                raise DomainValidationError("health_status must be a ProviderHealthStatus.")
            if health_status.provider_id != self._provider_id:
                raise DomainValidationError(
                    f"health_status.provider_id '{health_status.provider_id}' does not match "
                    f"provider_id '{self._provider_id}'."
                )
            self._health_status = health_status
        else:
            self._health_status = ProviderHealthStatus(
                provider_id=self._provider_id,
                is_healthy=True,
                checked_at=_DEFAULT_CHECKED_AT,
                latency_ms=Decimal("1"),
                message="Mock provider healthy",
            )

        if assets is not None and not isinstance(assets, Mapping):
            raise DomainValidationError("assets must be a mapping of symbol to UnderlyingAsset.")
        self._assets: dict[str, UnderlyingAsset] = {}
        for sym, asset in (assets or {}).items():
            norm_sym = normalize_trading_symbol(sym, "symbol")
            if not isinstance(asset, UnderlyingAsset):
                raise DomainValidationError(f"assets['{norm_sym}'] must be an UnderlyingAsset.")
            if asset.symbol != norm_sym:
                raise DomainValidationError(
                    f"assets['{norm_sym}'] symbol mismatch: asset.symbol='{asset.symbol}'."
                )
            if norm_sym in self._assets:
                raise DomainValidationError(
                    f"Duplicate normalized symbol '{norm_sym}' in assets mapping."
                )
            self._assets[norm_sym] = asset

        if ohlcv_series is not None and not isinstance(ohlcv_series, Mapping):
            raise DomainValidationError("ohlcv_series must be a mapping.")
        self._ohlcv: dict[tuple[str, BarInterval], HistoricalOHLCVSeries] = {}
        for key, series in (ohlcv_series or {}).items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise DomainValidationError(
                    "ohlcv_series keys must be (symbol, BarInterval) tuples."
                )
            sym, interval = key
            norm_sym = normalize_trading_symbol(sym, "symbol")
            if not isinstance(interval, BarInterval):
                raise DomainValidationError(
                    f"ohlcv_series key interval for '{norm_sym}' must be a BarInterval."
                )
            if not isinstance(series, HistoricalOHLCVSeries):
                raise DomainValidationError(
                    f"ohlcv_series[('{norm_sym}', '{interval.value}')] must be a "
                    "HistoricalOHLCVSeries."
                )
            if series.asset.symbol != norm_sym:
                raise DomainValidationError(
                    f"ohlcv_series['{norm_sym}'] symbol mismatch: "
                    f"series.asset.symbol='{series.asset.symbol}'."
                )
            if series.interval != interval:
                raise DomainValidationError(
                    f"ohlcv_series['{norm_sym}'] interval mismatch: "
                    f"series.interval='{series.interval.value}' != '{interval.value}'."
                )
            if (norm_sym, interval) in self._ohlcv:
                raise DomainValidationError(
                    f"Duplicate normalized OHLCV key ('{norm_sym}', '{interval.value}') "
                    "in ohlcv_series."
                )
            self._ohlcv[(norm_sym, interval)] = series

        if underlying_quotes is not None and not isinstance(underlying_quotes, Mapping):
            raise DomainValidationError("underlying_quotes must be a mapping.")
        self._quotes: dict[str, UnderlyingQuote] = {}
        for sym, quote in (underlying_quotes or {}).items():
            norm_sym = normalize_trading_symbol(sym, "symbol")
            if not isinstance(quote, UnderlyingQuote):
                raise DomainValidationError(
                    f"underlying_quotes['{norm_sym}'] must be an UnderlyingQuote."
                )
            if quote.asset.symbol != norm_sym:
                raise DomainValidationError(
                    f"underlying_quotes['{norm_sym}'] symbol mismatch: "
                    f"quote.asset.symbol='{quote.asset.symbol}'."
                )
            if norm_sym in self._quotes:
                raise DomainValidationError(
                    f"Duplicate normalized symbol '{norm_sym}' in underlying_quotes mapping."
                )
            self._quotes[norm_sym] = quote

        if option_chains is not None and not isinstance(option_chains, Mapping):
            raise DomainValidationError("option_chains must be a mapping.")
        self._chains: dict[tuple[str, date | None], OptionChainSnapshot] = {}
        for chain_key, chain in (option_chains or {}).items():
            if not isinstance(chain_key, tuple) or len(chain_key) != 2:
                raise DomainValidationError("option_chains keys must be (symbol, date | None).")
            sym, exp_raw = chain_key
            norm_sym = normalize_trading_symbol(sym, "symbol")
            exp = validate_strict_date(exp_raw, "expiration_date") if exp_raw is not None else None
            if not isinstance(chain, OptionChainSnapshot):
                raise DomainValidationError(
                    f"option_chains[('{norm_sym}', {exp!r})] must be an OptionChainSnapshot."
                )
            if chain.underlying.symbol != norm_sym:
                raise DomainValidationError(
                    f"option_chains['{norm_sym}'] symbol mismatch: "
                    f"chain.underlying.symbol='{chain.underlying.symbol}'."
                )
            if exp is not None and any(
                entry.contract.expiration_date != exp for entry in chain.entries
            ):
                raise DomainValidationError(
                    f"option_chains[('{norm_sym}', {exp.isoformat()})] contains entries with "
                    "mismatched expiration_date."
                )
            if (norm_sym, exp) in self._chains:
                exp_label = exp.isoformat() if exp is not None else "None"
                raise DomainValidationError(
                    f"Duplicate normalized option chain key ('{norm_sym}', {exp_label}) "
                    "in option_chains."
                )
            self._chains[(norm_sym, exp)] = chain

        if scripted_outcomes is not None and not isinstance(scripted_outcomes, Mapping):
            raise DomainValidationError("scripted_outcomes must be a mapping.")
        validated_outcomes: dict[str, deque[Exception | None]] = {}
        for method, outcomes in (scripted_outcomes or {}).items():
            cleaned_method, queue = _validate_outcome_sequence(method, outcomes)
            validated_outcomes[cleaned_method] = queue

        self._lock = threading.Lock()
        self._outcomes: dict[str, deque[Exception | None]] = validated_outcomes
        self._call_counts: dict[str, int] = {}

    @property
    def provider_id(self) -> str:
        """Return unique identifier for this mock provider."""
        return self._provider_id

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return immutable capability declaration for this mock provider."""
        return self._capabilities

    def set_outcomes(self, method_name: str, outcomes: Sequence[Exception | None]) -> None:
        """Replace scripted outcome queue (`Exception` or `None` for success) for `method_name`."""
        cleaned, queue = _validate_outcome_sequence(method_name, outcomes)
        with self._lock:
            self._outcomes[cleaned] = queue

    def call_count(self, method_name: str) -> int:
        """Return recorded invocation count for `method_name`."""
        with self._lock:
            return self._call_counts.get(method_name, 0)

    def _record_and_maybe_raise(self, method_name: str) -> None:
        with self._lock:
            self._call_counts[method_name] = self._call_counts.get(method_name, 0) + 1
            queue = self._outcomes.get(method_name)
            if queue:
                outcome = queue.popleft()
                if outcome is not None:
                    raise outcome

    def health_check(self) -> ProviderHealthStatus:
        """Return deterministic health status (or raise scripted failure)."""
        self._record_and_maybe_raise("health_check")
        return self._health_status

    def get_underlying_asset(self, symbol: str) -> UnderlyingAsset:
        """Return normalized UnderlyingAsset for `symbol` or raise SymbolNotFoundError."""
        self._record_and_maybe_raise("get_underlying_asset")
        norm = normalize_trading_symbol(symbol, "symbol")
        asset = self._assets.get(norm)
        if asset is None:
            raise SymbolNotFoundError(
                f"Symbol '{norm}' not found in provider '{self._provider_id}'."
            )
        return asset

    def get_historical_ohlcv(
        self,
        symbol: str,
        *,
        interval: BarInterval,
        start: datetime,
        end: datetime,
    ) -> HistoricalOHLCVSeries:
        """Return historical OHLCV bars for `symbol` within `[start, end]`."""
        self._record_and_maybe_raise("get_historical_ohlcv")
        if not self._capabilities.supports_historical_ohlcv:
            raise ProviderUnavailableError(
                f"Provider '{self._provider_id}' does not support historical OHLCV data."
            )
        if not isinstance(interval, BarInterval):
            raise DomainValidationError("interval must be a BarInterval enum member.")
        if interval not in self._capabilities.supported_intervals:
            raise ProviderUnavailableError(
                f"Provider '{self._provider_id}' does not support interval '{interval.value}'."
            )
        start_utc = validate_utc_timestamp(start, "start")
        end_utc = validate_utc_timestamp(end, "end")
        if start_utc > end_utc:
            raise DomainValidationError("start timestamp cannot be after end timestamp.")

        norm = normalize_trading_symbol(symbol, "symbol")
        series = self._ohlcv.get((norm, interval))
        if series is None:
            raise SymbolNotFoundError(
                f"Historical OHLCV for '{norm}' ({interval.value}) not found in "
                f"provider '{self._provider_id}'."
            )
        filtered = tuple(bar for bar in series.bars if start_utc <= bar.bar_timestamp <= end_utc)
        if not filtered:
            raise SymbolNotFoundError(
                f"No OHLCV bars found for '{norm}' ({interval.value}) in requested window."
            )
        if len(filtered) == len(series.bars):
            return series
        return series.model_copy(update={"bars": filtered})

    def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
        """Return normalized UnderlyingQuote for `symbol` or raise SymbolNotFoundError."""
        self._record_and_maybe_raise("get_underlying_quote")
        if not self._capabilities.supports_underlying_quotes:
            raise ProviderUnavailableError(
                f"Provider '{self._provider_id}' does not support underlying quotes."
            )
        norm = normalize_trading_symbol(symbol, "symbol")
        quote = self._quotes.get(norm)
        if quote is None:
            raise SymbolNotFoundError(
                f"Underlying quote for '{norm}' not found in provider '{self._provider_id}'."
            )
        return quote

    def get_option_chain(
        self,
        symbol: str,
        *,
        expiration_date: date | None = None,
    ) -> OptionChainSnapshot:
        """Return normalized OptionChainSnapshot for `symbol` and optional `expiration_date`."""
        self._record_and_maybe_raise("get_option_chain")
        if not self._capabilities.supports_option_chains:
            raise ProviderUnavailableError(
                f"Provider '{self._provider_id}' does not support option chains."
            )
        exp = (
            validate_strict_date(expiration_date, "expiration_date")
            if expiration_date is not None
            else None
        )
        norm = normalize_trading_symbol(symbol, "symbol")
        exact = self._chains.get((norm, exp))
        if exact is not None:
            return exact
        if exp is not None:
            full_chain = self._chains.get((norm, None))
            if full_chain is not None:
                filtered = tuple(
                    entry for entry in full_chain.entries if entry.contract.expiration_date == exp
                )
                if not filtered:
                    raise SymbolNotFoundError(
                        f"No option chain entries for '{norm}' expiring {exp.isoformat()}."
                    )
                return full_chain.model_copy(update={"entries": filtered})
        raise SymbolNotFoundError(
            f"Option chain for '{norm}' not found in provider '{self._provider_id}'."
        )

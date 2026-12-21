"""Historical market-data provider protocol and deterministic offline mock provider."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import BarInterval
from core.models.market_data import _validate_bar_interval
from core.validators import validate_strict_date
from market_data.historical._common import (
    MAX_BATCH_OBSERVATIONS,
    MAX_IDENTIFIER_LENGTH,
    MAX_PROVIDER_PAGE_SIZE,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_text,
    validate_sequence_input,
    validate_sha256_hex,
    validate_strict_bool,
    validate_strict_int,
)
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import DataOrigin
from market_data.historical.exceptions import (
    HistoricalCausalityError,
    HistoricalProviderError,
    HistoricalValidationError,
)
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import (
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
    _validate_data_origin,
)

__all__ = [
    "HistoricalDataProvider",
    "HistoricalProviderCapabilities",
    "HistoricalProviderRequest",
    "HistoricalProviderResponse",
    "MockHistoricalDataProvider",
]

RecordT = TypeVar("RecordT")


class HistoricalProviderCapabilities(BaseModel):
    """Explicit capability declaration avoiding silent assumptions across sources."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_id: str
    dataset_id: str
    supports_instruments: bool = True
    supports_option_contracts: bool = True
    supports_underlying_observations: bool = True
    supports_option_quotes: bool = True
    supports_two_sided_l1_quotes: bool = False
    supports_price_bars: bool = True
    supported_intervals: tuple[BarInterval, ...] = (BarInterval.ONE_DAY,)
    supported_origins: tuple[DataOrigin, ...] = (DataOrigin.OBSERVED,)
    max_batch_size: int = MAX_PROVIDER_PAGE_SIZE
    notes: str | None = None

    @field_validator("provider_id", "dataset_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator(
        "supports_instruments",
        "supports_option_contracts",
        "supports_underlying_observations",
        "supports_option_quotes",
        "supports_two_sided_l1_quotes",
        "supports_price_bars",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))

    @field_validator("supported_intervals", mode="before")
    @classmethod
    def _val_intervals(cls, value: object) -> tuple[BarInterval, ...]:
        raw = validate_sequence_input(value, "supported_intervals", max_items=16)
        return tuple(_validate_bar_interval(item) for item in raw)

    @field_validator("supported_origins", mode="before")
    @classmethod
    def _val_origins(cls, value: object) -> tuple[DataOrigin, ...]:
        raw = validate_sequence_input(value, "supported_origins", max_items=16, min_items=1)
        return tuple(_validate_data_origin(item) for item in raw)

    @field_validator("max_batch_size", mode="before")
    @classmethod
    def _val_batch(cls, value: object) -> int:
        return validate_strict_int(
            value, "max_batch_size", minimum=1, maximum=MAX_PROVIDER_PAGE_SIZE
        )


class HistoricalProviderRequest(BaseModel):
    """Typed, bounded historical retrieval request supporting cursor pagination."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying_ids: tuple[str, ...] = ()
    canonical_instrument_ids: tuple[str, ...] = ()
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    expiration_date: date | None = None
    bar_interval: BarInterval | None = None
    cursor: str | None = None
    limit: int = 1_000

    @field_validator("underlying_ids", "canonical_instrument_ids", mode="before")
    @classmethod
    def _val_id_lists(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = validate_sequence_input(value, str(info.field_name), max_items=500)
        return tuple(
            validate_bounded_text(item, f"{info.field_name}[]", max_length=MAX_IDENTIFIER_LENGTH)
            for item in raw
        )

    @field_validator("start_utc", "end_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _val_exp(cls, value: object) -> date | None:
        if value is None:
            return None
        return validate_strict_date(value, "expiration_date")

    @field_validator("bar_interval", mode="before")
    @classmethod
    def _val_bar_int(cls, value: object) -> BarInterval | None:
        if value is None:
            return None
        return _validate_bar_interval(value)

    @field_validator("cursor", mode="before")
    @classmethod
    def _val_cursor(cls, value: object) -> str | None:
        return validate_optional_bounded_text(value, "cursor", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("limit", mode="before")
    @classmethod
    def _val_limit(cls, value: object) -> int:
        return validate_strict_int(value, "limit", minimum=1, maximum=MAX_PROVIDER_PAGE_SIZE)

    @model_validator(mode="after")
    def _val_range(self) -> HistoricalProviderRequest:
        if (
            self.start_utc is not None
            and self.end_utc is not None
            and self.end_utc < self.start_utc
        ):
            raise HistoricalCausalityError("Request end_utc cannot precede start_utc.")
        return self


class HistoricalProviderResponse[ItemT](BaseModel):
    """Typed paginated historical response carrying dataset & source provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_id: str
    dataset_id: str
    source_identifier: str
    retrieved_at_utc: datetime
    records: tuple[ItemT, ...]
    next_cursor: str | None = None
    has_more: bool = False
    truncated_or_capped: bool = False
    source_checksum_sha256: str | None = None

    @field_validator("provider_id", "dataset_id", "source_identifier", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("retrieved_at_utc", mode="before")
    @classmethod
    def _val_ret_ts(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "retrieved_at_utc")

    @field_validator("next_cursor", mode="before")
    @classmethod
    def _val_cursor(cls, value: object) -> str | None:
        return validate_optional_bounded_text(
            value, "next_cursor", max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("has_more", "truncated_or_capped", mode="before")
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))

    @field_validator("source_checksum_sha256", mode="before")
    @classmethod
    def _val_sha(cls, value: object) -> str | None:
        return validate_sha256_hex(value, "source_checksum_sha256")

    @model_validator(mode="after")
    def _val_pagination(self) -> HistoricalProviderResponse[ItemT]:
        if len(self.records) > MAX_BATCH_OBSERVATIONS:
            raise HistoricalValidationError("Provider response exceeds MAX_BATCH_OBSERVATIONS.")
        if self.has_more and self.next_cursor is None:
            raise HistoricalValidationError("Response with has_more=True must specify next_cursor.")
        return self


@runtime_checkable
class HistoricalDataProvider(Protocol):
    """Provider-independent contract for historical datasets (zero direct storage coupling)."""

    @property
    def provider_id(self) -> str:
        """Return unique identifier for this historical data provider."""
        ...

    @property
    def dataset_id(self) -> str:
        """Return dataset version/series identifier."""
        ...

    @property
    def capabilities(self) -> HistoricalProviderCapabilities:
        """Return explicit declaration of supported record kinds and data origins."""
        ...

    def fetch_instruments(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalInstrumentVersion]:
        """Retrieve filtered historical instrument versions."""
        ...

    def fetch_option_contracts(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalOptionContract]:
        """Retrieve filtered historical option contract specifications."""
        ...

    def fetch_underlying_observations(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalUnderlyingObservation]:
        """Retrieve filtered historical underlying price observations."""
        ...

    def fetch_option_quotes(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalOptionQuote | Mapping[str, Any]]:
        """Retrieve option quotes or raw candidate payloads for coordinator validation."""
        ...

    def fetch_price_bars(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalPriceBar | Mapping[str, Any]]:
        """Retrieve historical OHLCV bars or raw candidate payloads."""
        ...


class MockHistoricalDataProvider:
    """Deterministic offline historical provider supporting pagination and injected faults."""

    def __init__(
        self,
        *,
        provider_id: str = "mock_historical",
        dataset_id: str = "mock_dataset_v1",
        instruments: Sequence[HistoricalInstrumentVersion] = (),
        contracts: Sequence[HistoricalOptionContract] = (),
        underlying_observations: Sequence[HistoricalUnderlyingObservation] = (),
        option_quotes: Sequence[HistoricalOptionQuote | Mapping[str, Any]] = (),
        price_bars: Sequence[HistoricalPriceBar | Mapping[str, Any]] = (),
        capabilities: HistoricalProviderCapabilities | None = None,
        retrieved_at_utc: datetime | None = None,
        error_on_method: Mapping[str, Exception] | None = None,
    ) -> None:
        self._provider_id = validate_bounded_text(
            provider_id, "provider_id", max_length=MAX_IDENTIFIER_LENGTH
        )
        self._dataset_id = validate_bounded_text(
            dataset_id, "dataset_id", max_length=MAX_IDENTIFIER_LENGTH
        )
        self._instruments = tuple(instruments)
        self._contracts = tuple(contracts)
        self._underlying_obs = tuple(underlying_observations)
        self._option_quotes = tuple(option_quotes)
        self._price_bars = tuple(price_bars)
        self._capabilities = capabilities or HistoricalProviderCapabilities(
            provider_id=self._provider_id,
            dataset_id=self._dataset_id,
            supports_two_sided_l1_quotes=True,
            supported_origins=(
                DataOrigin.OBSERVED,
                DataOrigin.EXCHANGE_SETTLEMENT,
                DataOrigin.RECONSTRUCTED,
                DataOrigin.SYNTHETIC,
            ),
        )
        self._retrieved_at_utc = validate_bounded_utc_timestamp(
            retrieved_at_utc or datetime(2025, 3, 28, 12, 0, tzinfo=self._utc()),
            "retrieved_at_utc",
        )
        self._error_on_method = dict(error_on_method or {})

    @staticmethod
    def _utc() -> Any:
        from datetime import UTC

        return UTC

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def dataset_id(self) -> str:
        return self._dataset_id

    @property
    def capabilities(self) -> HistoricalProviderCapabilities:
        return self._capabilities

    def _maybe_raise(self, method_name: str) -> None:
        exc = self._error_on_method.get(method_name)
        if exc is not None:
            if isinstance(exc, HistoricalProviderError):
                raise exc
            raise HistoricalProviderError(
                f"Mock provider injected failure in {method_name}: {exc}"
            ) from exc

    @staticmethod
    def _paginate(
        items: Sequence[RecordT], request: HistoricalProviderRequest
    ) -> tuple[tuple[RecordT, ...], str | None, bool, bool]:
        if len(items) == 0:
            return (), None, False, False
        offset = 0
        if request.cursor is not None:
            try:
                offset = int(request.cursor)
            except ValueError as exc:
                raise HistoricalProviderError(
                    f"Invalid pagination cursor '{request.cursor}'."
                ) from exc
            if offset < 0 or offset > len(items):
                raise HistoricalProviderError(
                    f"Pagination cursor '{request.cursor}' out of bounds."
                )
        page_size = min(request.limit, MAX_PROVIDER_PAGE_SIZE)
        end_idx = min(offset + page_size, len(items))
        has_more = end_idx < len(items)
        next_cur = str(end_idx) if has_more else None
        return tuple(items[offset:end_idx]), next_cur, has_more, has_more

    def _extract_ts(self, item: object) -> datetime | None:
        if isinstance(item, Mapping):
            raw = item.get("observation_timestamp_utc")
            if isinstance(raw, (datetime, str)):
                try:
                    return validate_bounded_utc_timestamp(raw, "observation_timestamp_utc")
                except HistoricalValidationError:
                    return None
            return None
        ts = getattr(item, "observation_timestamp_utc", None)
        return ts if isinstance(ts, datetime) else None

    def _filter_by_time_and_id(
        self,
        items: Sequence[RecordT],
        request: HistoricalProviderRequest,
        *,
        id_attr: str = "canonical_instrument_id",
        underlying_attr: str = "underlying_id",
    ) -> list[RecordT]:
        inst_set = set(request.canonical_instrument_ids)
        und_set = set(request.underlying_ids)
        out: list[RecordT] = []
        for item in items:
            if inst_set:
                cid = (
                    item.get(id_attr) if isinstance(item, Mapping) else getattr(item, id_attr, None)
                )
                if cid not in inst_set:
                    continue
            if und_set:
                uid = (
                    item.get(underlying_attr)
                    if isinstance(item, Mapping)
                    else getattr(item, underlying_attr, None)
                )
                if uid not in und_set:
                    continue
            ts = self._extract_ts(item)
            if ts is not None:
                if request.start_utc is not None and ts < request.start_utc:
                    continue
                if request.end_utc is not None and ts > request.end_utc:
                    continue
            out.append(item)
        return out

    def fetch_instruments(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalInstrumentVersion]:
        self._maybe_raise("fetch_instruments")
        filtered = self._filter_by_time_and_id(self._instruments, request)
        page, next_cur, has_more, capped = self._paginate(filtered, request)
        return HistoricalProviderResponse(
            provider_id=self._provider_id,
            dataset_id=self._dataset_id,
            source_identifier=self._provider_id,
            retrieved_at_utc=self._retrieved_at_utc,
            records=page,
            next_cursor=next_cur,
            has_more=has_more,
            truncated_or_capped=capped,
        )

    def fetch_option_contracts(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalOptionContract]:
        self._maybe_raise("fetch_option_contracts")
        inst_set = set(request.canonical_instrument_ids)
        und_set = set(request.underlying_ids)
        filtered: list[HistoricalOptionContract] = []
        for item in self._contracts:
            if inst_set and item.canonical_contract_id not in inst_set:
                continue
            if und_set and item.underlying_instrument_id not in und_set:
                continue
            if (
                request.expiration_date is not None
                and item.expiration_date != request.expiration_date
            ):
                continue
            filtered.append(item)
        page, next_cur, has_more, capped = self._paginate(filtered, request)
        return HistoricalProviderResponse(
            provider_id=self._provider_id,
            dataset_id=self._dataset_id,
            source_identifier=self._provider_id,
            retrieved_at_utc=self._retrieved_at_utc,
            records=page,
            next_cursor=next_cur,
            has_more=has_more,
            truncated_or_capped=capped,
        )

    def fetch_underlying_observations(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalUnderlyingObservation]:
        self._maybe_raise("fetch_underlying_observations")
        filtered = self._filter_by_time_and_id(
            self._underlying_obs,
            request,
            id_attr="underlying_id",
            underlying_attr="underlying_id",
        )
        page, next_cur, has_more, capped = self._paginate(filtered, request)
        return HistoricalProviderResponse(
            provider_id=self._provider_id,
            dataset_id=self._dataset_id,
            source_identifier=self._provider_id,
            retrieved_at_utc=self._retrieved_at_utc,
            records=page,
            next_cursor=next_cur,
            has_more=has_more,
            truncated_or_capped=capped,
        )

    def fetch_option_quotes(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalOptionQuote | Mapping[str, Any]]:
        self._maybe_raise("fetch_option_quotes")
        filtered = self._filter_by_time_and_id(
            self._option_quotes,
            request,
            id_attr="canonical_instrument_id",
            underlying_attr="underlying_id",
        )
        page, next_cur, has_more, capped = self._paginate(filtered, request)
        return HistoricalProviderResponse(
            provider_id=self._provider_id,
            dataset_id=self._dataset_id,
            source_identifier=self._provider_id,
            retrieved_at_utc=self._retrieved_at_utc,
            records=page,
            next_cursor=next_cur,
            has_more=has_more,
            truncated_or_capped=capped,
        )

    def fetch_price_bars(
        self, request: HistoricalProviderRequest
    ) -> HistoricalProviderResponse[HistoricalPriceBar | Mapping[str, Any]]:
        self._maybe_raise("fetch_price_bars")
        filtered = self._filter_by_time_and_id(self._price_bars, request)
        if request.bar_interval is not None:
            filtered = [
                b
                for b in filtered
                if (
                    b.get("interval") == request.bar_interval.value
                    if isinstance(b, Mapping)
                    else getattr(b, "interval", None) == request.bar_interval
                )
            ]
        page, next_cur, has_more, capped = self._paginate(filtered, request)
        return HistoricalProviderResponse(
            provider_id=self._provider_id,
            dataset_id=self._dataset_id,
            source_identifier=self._provider_id,
            retrieved_at_utc=self._retrieved_at_utc,
            records=page,
            next_cursor=next_cur,
            has_more=has_more,
            truncated_or_capped=capped,
        )

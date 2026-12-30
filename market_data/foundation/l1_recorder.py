"""Prospective Upstox L1 option-chain and WebSocket tick recording readiness (Phase 13.3 Stage 7).

Strictly fail-closed governance around live L1 capture:
- Never stores or emits credentials/secrets.
- Never authorizes live WebSocket/REST recording without BOTH valid non-mock credentials
  in runtime configuration AND explicit user authorization (`explicit_user_authorization=True`).
- Preserves exchange timestamps (`quote_timestamp_utc`, `observation_timestamp_utc`) distinct from
  local receipt timestamps (`available_at_utc`) for L1 records (`DataOrigin.OBSERVED`).
- Never mislabels EOD settlement prices as L1 bid/ask quotes or `OBSERVED_L1_SIZE`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from config.settings import AppSettings, load_settings
from core.exceptions import ConfigurationError, ProviderAuthenticationError
from core.models.market_data import OptionChainSnapshot
from market_data.foundation._common import (
    MAX_IDENTIFIER_LENGTH,
    coerce_opt_pos_decimal_field,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_dataset_version,
    validate_strict_bool,
    validate_strict_int,
)
from market_data.foundation.chain_assembler import (
    ChainAssemblyResult,
    assemble_option_chain_snapshot,
)
from market_data.foundation.enums import ChainAssemblyMode
from market_data.foundation.exceptions import FoundationValidationError
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import DataOrigin
from market_data.historical.quality import QualityPolicyConfig
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionQuote,
    HistoricalUnderlyingObservation,
)
from market_data.streaming import StreamTickEvent

__all__ = [
    "REQUIRED_L1_CAPTURE_FIELDS",
    "UPSTOX_PROSPECTIVE_AUTH_GUIDE",
    "UpstoxAuthReadinessReport",
    "UpstoxProspectiveL1Recorder",
    "inspect_upstox_l1_readiness",
]

REQUIRED_L1_CAPTURE_FIELDS: tuple[str, ...] = (
    "underlying_spot",
    "option_bid",
    "option_ask",
    "bid_size",
    "ask_size",
    "volume",
    "open_interest",
    "exchange_timestamp_utc",
    "local_receipt_timestamp_utc",
)

UPSTOX_PROSPECTIVE_AUTH_GUIDE: str = (
    "Set OPTIONSLAB_MARKET_DATA_PROVIDER=upstox and provide OPTIONSLAB_MARKET_DATA_API_KEY, "
    "OPTIONSLAB_MARKET_DATA_API_SECRET, and a daily OAuth2 OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN "
    "in a local untracked .env file or process environment (never in source control), then pass "
    "explicit_user_authorization=True to enable prospective L1 capture."
)


class UpstoxAuthReadinessReport(BaseModel):
    """Sanitized operational readiness summary for prospective Upstox L1 capture."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_configured: str
    auth_token_present: bool
    api_key_present: bool
    api_secret_present: bool
    ws_market_data_feed_path: str
    rest_option_chain_path: str
    live_capture_authorized: bool
    blocking_reasons: tuple[str, ...]
    required_captured_fields: tuple[str, ...] = REQUIRED_L1_CAPTURE_FIELDS
    epistemic_guarantees: tuple[str, ...]

    @field_validator(
        "provider_configured",
        "ws_market_data_feed_path",
        "rest_option_chain_path",
        mode="before",
    )
    @classmethod
    def _val_texts(cls, value: object, info: object) -> str:
        name = getattr(info, "field_name", "text")
        return validate_bounded_text(value, str(name), max_length=256)

    @field_validator(
        "auth_token_present",
        "api_key_present",
        "api_secret_present",
        "live_capture_authorized",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: object) -> bool:
        name = getattr(info, "field_name", "flag")
        return validate_strict_bool(value, str(name))


def inspect_upstox_l1_readiness(
    settings: AppSettings | None = None,
    *,
    explicit_user_authorization: bool = False,
) -> UpstoxAuthReadinessReport:
    """Inspect runtime Upstox L1 capture readiness without exposing secrets or network I/O."""
    auth_flag = validate_strict_bool(explicit_user_authorization, "explicit_user_authorization")
    eff_settings = settings
    load_error: str | None = None
    if eff_settings is None:
        try:
            eff_settings = load_settings()
        except ConfigurationError as exc:
            load_error = str(exc)

    if eff_settings is None:
        return UpstoxAuthReadinessReport(
            provider_configured="unconfigured",
            auth_token_present=False,
            api_key_present=False,
            api_secret_present=False,
            ws_market_data_feed_path="/v3/feed/market-data-feed",
            rest_option_chain_path="/v2/option/chain",
            live_capture_authorized=False,
            blocking_reasons=(
                f"Settings load failed cleanly: {load_error}",
                UPSTOX_PROSPECTIVE_AUTH_GUIDE,
            ),
            epistemic_guarantees=(
                "Historical Bhavcopy EOD settlements can never be promoted to L1 quotes.",
                "Prospective L1 records always carry DataOrigin.OBSERVED and two-sided sizes.",
            ),
        )

    provider = eff_settings.market_data_provider.lower()
    token_present = eff_settings.market_data_access_token is not None
    key_present = eff_settings.market_data_api_key is not None
    secret_present = eff_settings.market_data_api_secret is not None

    reasons: list[str] = []
    if provider != "upstox":
        reasons.append(
            f"Configured market_data_provider is '{provider}'; Upstox L1 capture requires 'upstox'."
        )
    if not token_present:
        reasons.append(
            "OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN missing; Upstox REST/WS v3 calls are blocked."
        )
    if not auth_flag:
        reasons.append(
            "Explicit user authorization was not granted (explicit_user_authorization=False)."
        )

    return UpstoxAuthReadinessReport(
        provider_configured=provider,
        auth_token_present=token_present,
        api_key_present=key_present,
        api_secret_present=secret_present,
        ws_market_data_feed_path="/v3/feed/market-data-feed",
        rest_option_chain_path="/v2/option/chain",
        live_capture_authorized=(provider == "upstox" and token_present and auth_flag),
        blocking_reasons=tuple(reasons),
        epistemic_guarantees=(
            "Historical Bhavcopy EOD settlements can never be promoted to L1 quotes.",
            "Prospective L1 records always carry DataOrigin.OBSERVED and two-sided bid/ask sizes.",
            "Exchange timestamps (quote_timestamp_utc) stay distinct from receipt timestamps.",
        ),
    )


class UpstoxProspectiveL1Recorder:
    """Converts verified Upstox REST snapshots & WebSocket ticks into canonical L1 records.

    Live network activation is fail-closed via `require_live_authorization()`, while deterministic
    normalization methods allow offline verification of recorded/replayed Upstox payloads.
    """

    def __init__(
        self,
        *,
        source_identifier: str = "upstox_v3_ws_rest",
        currency: str = "INR",
        explicit_user_authorization: bool = False,
        settings: AppSettings | None = None,
        max_synchrony_lag_seconds: int = 5,
    ) -> None:
        self._source_identifier = validate_bounded_text(
            source_identifier, "source_identifier", max_length=MAX_IDENTIFIER_LENGTH
        )
        self._currency = validate_bounded_text(currency, "currency", uppercase=True, max_length=16)
        self._explicit_user_authorization = validate_strict_bool(
            explicit_user_authorization, "explicit_user_authorization"
        )
        self._settings = settings
        self._max_synchrony_lag_seconds = validate_strict_int(
            max_synchrony_lag_seconds, "max_synchrony_lag_seconds", minimum=0, maximum=300
        )

    def inspect_readiness(self) -> UpstoxAuthReadinessReport:
        """Return sanitized credential & authorization readiness without exposing secrets."""
        return inspect_upstox_l1_readiness(
            self._settings,
            explicit_user_authorization=self._explicit_user_authorization,
        )

    def require_live_authorization(self) -> UpstoxAuthReadinessReport:
        """Fail closed unless valid Upstox credentials AND explicit authorization exist."""
        report = self.inspect_readiness()
        if not report.live_capture_authorized:
            raise ProviderAuthenticationError(
                "Upstox prospective L1 live capture is disabled: "
                + "; ".join(report.blocking_reasons)
            )
        return report

    def record_option_chain_snapshot(
        self,
        snapshot: OptionChainSnapshot,
        *,
        snapshot_id: str,
        canonical_underlying_id: str | None = None,
        contracts_by_id: Mapping[str, HistoricalOptionContract] | None = None,
        instrument_id_map: Mapping[str, str] | None = None,
        dataset_version: str = "prospective-l1-v1",
        quality_policy: QualityPolicyConfig | None = None,
        strict_reject_bad_quotes: bool = False,
    ) -> tuple[
        HistoricalUnderlyingObservation, tuple[HistoricalOptionQuote, ...], ChainAssemblyResult
    ]:
        """Normalize an observed Upstox `OptionChainSnapshot` into GOLD L1 `ChainAssemblyResult`."""
        clean_sid = validate_bounded_text(
            snapshot_id, "snapshot_id", max_length=MAX_IDENTIFIER_LENGTH
        )
        clean_ver = validate_dataset_version(dataset_version, "dataset_version")
        if not isinstance(snapshot, OptionChainSnapshot):
            raise FoundationValidationError("snapshot must be a core OptionChainSnapshot.")

        prov = HistoricalDataProvenance(
            source=self._source_identifier,
            data_origin=DataOrigin.OBSERVED,
            dataset_id=clean_ver,
            is_adjusted=False,
        )
        und_q = snapshot.underlying_quote.quote
        spot_price = (
            und_q.last_price
            if und_q.last_price is not None
            else (und_q.mid_price if und_q.mid_price is not None else und_q.bid or und_q.ask)
        )
        if spot_price is None:
            raise FoundationValidationError(
                "OptionChainSnapshot underlying quote has no usable price."
            )

        und_id = canonical_underlying_id or snapshot.underlying.asset_id
        underlying_obs = HistoricalUnderlyingObservation(
            underlying_id=und_id,
            price=spot_price,
            bid=und_q.bid,
            ask=und_q.ask,
            bid_size=und_q.bid_size,
            ask_size=und_q.ask_size,
            volume=snapshot.underlying_quote.volume,
            currency=und_q.currency,
            quote_timestamp_utc=und_q.quote_timestamp,
            observation_timestamp_utc=snapshot.valuation_timestamp,
            available_at_utc=snapshot.retrieved_at,
            session_status=snapshot.session_status,
            quality_status=und_q.quality_status,
            provenance=prov,
        )

        hist_quotes: list[HistoricalOptionQuote] = []
        if snapshot.valuation_timestamp > snapshot.retrieved_at:
            raise FoundationValidationError(
                "OptionChainSnapshot valuation_timestamp precedes or mismatches retrieved_at."
            )
        for entry in snapshot.entries:
            mapped_id = (
                instrument_id_map.get(entry.contract.contract_id, entry.contract.contract_id)
                if instrument_id_map is not None
                else entry.contract.contract_id
            )
            q = entry.quote
            if q.quote_timestamp > snapshot.retrieved_at:
                raise FoundationValidationError(
                    f"Option quote timestamp ({q.quote_timestamp.isoformat()}) follows "
                    f"snapshot retrieved_at ({snapshot.retrieved_at.isoformat()})."
                )
            obs_ts = max(q.quote_timestamp, snapshot.valuation_timestamp)
            if obs_ts > snapshot.retrieved_at:
                raise FoundationValidationError(
                    f"Derived observation timestamp ({obs_ts.isoformat()}) follows "
                    f"snapshot retrieved_at ({snapshot.retrieved_at.isoformat()})."
                )
            hist_quotes.append(
                HistoricalOptionQuote(
                    canonical_instrument_id=mapped_id,
                    currency=q.currency,
                    bid=q.bid,
                    ask=q.ask,
                    bid_size=q.bid_size,
                    ask_size=q.ask_size,
                    last_price=q.last_price,
                    closing_settlement_price=None,
                    volume=entry.volume,
                    open_interest=entry.open_interest,
                    observed_implied_volatility=None,
                    underlying_spot_price=spot_price,
                    underlying_timestamp_utc=und_q.quote_timestamp,
                    quote_timestamp_utc=q.quote_timestamp,
                    observation_timestamp_utc=obs_ts,
                    available_at_utc=snapshot.retrieved_at,
                    session_status=snapshot.session_status,
                    quality_status=q.quality_status,
                    provenance=prov,
                )
            )

        assembled = assemble_option_chain_snapshot(
            snapshot_id=clean_sid,
            underlying=underlying_obs,
            quotes=hist_quotes,
            mode=ChainAssemblyMode.OBSERVED_L1_QUOTES,
            contracts_by_id=contracts_by_id,
            policy=quality_policy,
            max_synchrony_lag_seconds=self._max_synchrony_lag_seconds,
            strict_reject_bad_quotes=strict_reject_bad_quotes,
        )
        return underlying_obs, tuple(hist_quotes), assembled

    def record_stream_tick(
        self,
        tick: StreamTickEvent,
        *,
        observation_kind: Literal["OPTION", "UNDERLYING"],
        canonical_instrument_id: str | None = None,
        underlying_spot_price: Decimal | None = None,
        underlying_timestamp_utc: datetime | None = None,
        dataset_version: str = "prospective-l1-v1",
    ) -> HistoricalOptionQuote | HistoricalUnderlyingObservation:
        """Convert a normalized WebSocket `StreamTickEvent` into a causal L1 observation."""
        if not isinstance(tick, StreamTickEvent):
            raise FoundationValidationError("tick must be a StreamTickEvent.")
        clean_ver = validate_dataset_version(dataset_version, "dataset_version")
        target_id = validate_bounded_text(
            canonical_instrument_id or tick.instrument_key,
            "canonical_instrument_id",
            max_length=MAX_IDENTIFIER_LENGTH,
        )
        q = tick.quote
        exch_ts = validate_bounded_utc_timestamp(q.quote_timestamp, "quote.quote_timestamp")
        recv_ts = validate_bounded_utc_timestamp(tick.received_at, "tick.received_at")
        if recv_ts < exch_ts:
            raise FoundationValidationError(
                f"Local receipt timestamp ({recv_ts.isoformat()}) precedes exchange timestamp "
                f"({exch_ts.isoformat()})."
            )
        prov = HistoricalDataProvenance(
            source=self._source_identifier,
            data_origin=DataOrigin.OBSERVED,
            dataset_id=clean_ver,
            is_adjusted=False,
        )

        if observation_kind == "UNDERLYING":
            spot = (
                q.last_price
                if q.last_price is not None
                else (q.mid_price if q.mid_price is not None else q.bid or q.ask)
            )
            if spot is None:
                raise FoundationValidationError(
                    "Underlying StreamTickEvent lacks any positive price field."
                )
            return HistoricalUnderlyingObservation(
                underlying_id=target_id,
                price=spot,
                bid=q.bid,
                ask=q.ask,
                bid_size=q.bid_size,
                ask_size=q.ask_size,
                volume=tick.volume,
                currency=q.currency or self._currency,
                quote_timestamp_utc=exch_ts,
                observation_timestamp_utc=exch_ts,
                available_at_utc=recv_ts,
                session_status=tick.session_status,
                quality_status=q.quality_status,
                provenance=prov,
            )

        if observation_kind != "OPTION":
            raise FoundationValidationError(
                f"Unsupported observation_kind '{observation_kind}'; expected OPTION or UNDERLYING."
            )

        eff_spot = coerce_opt_pos_decimal_field(underlying_spot_price, "underlying_spot_price")
        eff_spot_ts = (
            validate_bounded_utc_timestamp(underlying_timestamp_utc, "underlying_timestamp_utc")
            if underlying_timestamp_utc is not None
            else None
        )
        return HistoricalOptionQuote(
            canonical_instrument_id=target_id,
            currency=q.currency or self._currency,
            bid=q.bid,
            ask=q.ask,
            bid_size=q.bid_size,
            ask_size=q.ask_size,
            last_price=q.last_price,
            closing_settlement_price=None,
            volume=tick.volume,
            open_interest=tick.open_interest,
            observed_implied_volatility=None,
            underlying_spot_price=eff_spot,
            underlying_timestamp_utc=eff_spot_ts,
            quote_timestamp_utc=exch_ts,
            observation_timestamp_utc=exch_ts,
            available_at_utc=recv_ts,
            session_status=tick.session_status,
            quality_status=q.quality_status,
            provenance=prov,
        )

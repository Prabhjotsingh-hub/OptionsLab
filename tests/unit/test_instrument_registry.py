"""Unit tests for canonical instrument models and InstrumentRegistry (Stage 7.4.3)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from core.enums import AssetCategory, ExerciseStyle, OptionType, SettlementType
from core.exceptions import (
    DomainValidationError,
    ProviderDataNormalizationError,
    SymbolNotFoundError,
)
from market_data.instruments import (
    AmbiguousInstrumentError,
    CanonicalInstrumentRecord,
    InstrumentKind,
    InstrumentRegistry,
    InstrumentRegistryStateError,
    InstrumentStatus,
)

_T0 = datetime(2026, 3, 20, 4, 0, tzinfo=UTC)


def _spot(
    key: str = "NSE_EQ|INE002A01018",
    *,
    exchange: str = "NSE",
    segment: str = "NSE_EQ",
    symbol: str = "RELIANCE",
    token: str = "2885",
    kind: InstrumentKind = InstrumentKind.EQUITY,
    currency: str | None = None,
) -> CanonicalInstrumentRecord:
    return CanonicalInstrumentRecord(
        instrument_key=key,
        exchange=exchange,
        segment=segment,
        exchange_token=token,
        trading_symbol=symbol,
        display_name=f"{symbol} LTD",
        instrument_kind=kind,
        currency=currency,
        source_provider="upstox",
        metadata={"short_name": symbol},
    )


def _opt(
    key: str = "NSE_FO|48101",
    *,
    exchange: str = "NSE",
    segment: str = "NSE_FO",
    symbol: str = "NIFTY 24000 CE 26 MAR 26",
    token: str = "48101",
    underlying_key: str = "NSE_INDEX|Nifty 50",
    underlying_symbol: str = "NIFTY",
    option_type: OptionType = OptionType.CALL,
    strike: Decimal = Decimal("24000"),
    expiry: date = date(2026, 3, 26),
    multiplier: Decimal = Decimal("75"),
    status: InstrumentStatus = InstrumentStatus.ACTIVE,
    exercise_style: ExerciseStyle | None = None,
    currency: str | None = None,
) -> CanonicalInstrumentRecord:
    return CanonicalInstrumentRecord(
        instrument_key=key,
        exchange=exchange,
        segment=segment,
        exchange_token=token,
        trading_symbol=symbol,
        instrument_kind=InstrumentKind.OPTION,
        option_type=option_type,
        strike_price=strike,
        expiration_date=expiry,
        exercise_style=exercise_style,
        multiplier=multiplier,
        underlying_key=underlying_key,
        underlying_symbol=underlying_symbol,
        underlying_kind=InstrumentKind.INDEX,
        currency=currency,
        status=status,
        source_provider="upstox",
    )


class TestCanonicalInstrumentModel:
    """Verify field validation, immutability, non-fabrication, and domain conversion."""

    def test_immutability_and_explicit_conversion_requirements(self) -> None:
        opt = _opt()
        assert opt.exercise_style is None
        assert opt.currency is None
        with pytest.raises(ValidationError):
            opt.trading_symbol = "MUTATED"  # type: ignore[misc]
        with pytest.raises(TypeError):
            opt.metadata["new_key"] = "val"  # type: ignore[index]

        # Must never silently fabricate exercise_style or currency when missing
        with pytest.raises(DomainValidationError, match="currency"):
            opt.to_option_contract(exercise_style=ExerciseStyle.EUROPEAN)
        with pytest.raises(DomainValidationError, match="exercise_style"):
            opt.to_option_contract(currency="INR")

        contract = opt.to_option_contract(
            currency="INR",
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH,
        )
        assert contract.contract_id == "NSE_FO|48101"
        assert contract.multiplier == Decimal("75")
        assert contract.exercise_style == ExerciseStyle.EUROPEAN
        assert contract.currency == "INR"

        spot = _spot(currency="INR")
        asset = spot.to_underlying_asset()
        assert asset.category == AssetCategory.EQUITY
        assert asset.exchange == "NSE"
        assert asset.currency == "INR"

        # Non-option cannot convert to OptionContract; option cannot convert to UnderlyingAsset
        with pytest.raises(DomainValidationError, match="OptionContract"):
            spot.to_option_contract(currency="INR", exercise_style=ExerciseStyle.EUROPEAN)
        with pytest.raises(DomainValidationError, match="UnderlyingAsset"):
            opt.to_underlying_asset(currency="INR")

    def test_cross_field_model_invariants_reject_invalid_specs(self) -> None:
        with pytest.raises(ValidationError, match="OPTION"):
            CanonicalInstrumentRecord(
                instrument_key="NSE_FO|1",
                exchange="NSE",
                segment="NSE_FO",
                trading_symbol="NIFTY 24000 CE",
                instrument_kind=InstrumentKind.OPTION,
                source_provider="upstox",
            )
        with pytest.raises(ValidationError, match="multiplier"):
            CanonicalInstrumentRecord(
                instrument_key="NSE_FO|2",
                exchange="NSE",
                segment="NSE_FO",
                trading_symbol="NIFTY 24000 CE",
                instrument_kind=InstrumentKind.OPTION,
                option_type=OptionType.CALL,
                strike_price=Decimal("24000"),
                expiration_date=date(2026, 3, 26),
                underlying_symbol="NIFTY",
                source_provider="upstox",
            )
        with pytest.raises(ValidationError, match="EQUITY"):
            CanonicalInstrumentRecord(
                instrument_key="NSE_EQ|1",
                exchange="NSE",
                segment="NSE_EQ",
                trading_symbol="TCS",
                instrument_kind=InstrumentKind.EQUITY,
                strike_price=Decimal("100"),
                source_provider="upstox",
            )
        with pytest.raises(ValidationError, match="FUTURE"):
            CanonicalInstrumentRecord(
                instrument_key="NSE_FO|3",
                exchange="NSE",
                segment="NSE_FO",
                trading_symbol="NIFTY FUT",
                instrument_kind=InstrumentKind.FUTURE,
                option_type=OptionType.CALL,
                expiration_date=date(2026, 3, 26),
                multiplier=Decimal("75"),
                underlying_symbol="NIFTY",
                source_provider="upstox",
            )


class TestInstrumentRegistryOperations:
    """Verify ingestion atomicity, indexes, resolution, ambiguity, and staleness."""

    def test_empty_registry_ingestion_replacement_and_atomic_rollback(self) -> None:
        now = _T0
        reg = InstrumentRegistry(max_age_seconds=60, utc_now_fn=lambda: now)
        assert reg.is_empty
        assert reg.count == 0
        with pytest.raises(InstrumentRegistryStateError, match="not ingested"):
            reg.ensure_ready(require_non_empty=True)

        # Empty batch is safe
        empty_summary = reg.replace_all([], master_timestamp=_T0)
        assert empty_summary.total_records == 0
        assert empty_summary.replaced is True

        # Ingest valid records
        eq = _spot()
        ce = _opt()
        summary = reg.ingest([eq, ce], master_timestamp=_T0)
        assert summary.total_records == 2
        assert summary.exchanges == ("NSE",)
        assert summary.segments == ("NSE_EQ", "NSE_FO")
        assert summary.active_count == 2
        assert reg.count == 2

        # Failed ingestion (duplicate key) must preserve previous snapshot completely untouched
        with pytest.raises(ProviderDataNormalizationError, match="Duplicate instrument_key"):
            reg.ingest([_opt(key="NSE_FO|NEW", token="999"), eq])
        assert reg.count == 2
        with pytest.raises(SymbolNotFoundError):
            reg.get_by_instrument_key("NSE_FO|NEW")

        # Duplicate identical under deduplicate_identical deduplicates; conflicting fails
        dedup_summary = reg.ingest([eq], duplicate_policy="deduplicate_identical")
        assert dedup_summary.deduplicated_count == 1
        assert reg.count == 2

        conflict_eq = eq.model_copy(update={"exchange_token": "999999"})
        with pytest.raises(ProviderDataNormalizationError, match="Conflicting duplicate"):
            reg.ingest([conflict_eq], duplicate_policy="deduplicate_identical")

        # Replacement removes stale index entries completely
        new_opt = _opt(key="NSE_FO|88888", symbol="NIFTY 25000 PE 02 APR 26", token="88888")
        rep_summary = reg.replace_all([new_opt], master_timestamp=_T0)
        assert rep_summary.total_records == 1
        assert reg.get_by_instrument_key("NSE_FO|88888") == new_opt
        with pytest.raises(SymbolNotFoundError):
            reg.get_by_instrument_key("NSE_EQ|INE002A01018")
        with pytest.raises(SymbolNotFoundError):
            reg.get_by_trading_symbol("RELIANCE")

        # Staleness check
        assert not reg.is_stale()
        now = _T0 + timedelta(seconds=120)
        assert reg.is_stale()
        with pytest.raises(InstrumentRegistryStateError, match="max_age_seconds"):
            reg.get_by_instrument_key("NSE_FO|88888")

    def test_lookup_resolution_disambiguation_and_inactive_handling(self) -> None:
        reg = InstrumentRegistry()
        nse_eq = _spot("NSE_EQ|INE002A01018", exchange="NSE", segment="NSE_EQ", token="2885")
        bse_eq = _spot("BSE_EQ|INE002A01018", exchange="BSE", segment="BSE_EQ", token="500325")
        ce_active = _opt(
            key="NSE_FO|48101",
            strike=Decimal("24000.00"),
            status=InstrumentStatus.ACTIVE,
        )
        ce_expired = _opt(
            key="NSE_FO|40001",
            symbol="NIFTY 24000 CE 26 FEB 26",
            token="40001",
            expiry=date(2026, 2, 26),
            strike=Decimal("24000"),
            status=InstrumentStatus.EXPIRED,
        )
        pe_suspended = _opt(
            key="NSE_FO|48102",
            symbol="NIFTY 24000 PE 26 MAR 26",
            token="48102",
            option_type=OptionType.PUT,
            strike=Decimal("24000"),
            status=InstrumentStatus.SUSPENDED,
        )
        pe_unknown = _opt(
            key="NSE_FO|48103",
            symbol="NIFTY 24500 PE 26 MAR 26",
            token="48103",
            option_type=OptionType.PUT,
            strike=Decimal("24500"),
            status=InstrumentStatus.UNKNOWN,
        )
        reg.ingest([nse_eq, bse_eq, ce_active, ce_expired, pe_suspended, pe_unknown])

        # Ambiguous trading_symbol across exchanges vs qualified resolution
        with pytest.raises(AmbiguousInstrumentError):
            reg.get_by_trading_symbol("RELIANCE")
        assert reg.get_by_trading_symbol("RELIANCE", exchange="NSE") == nse_eq
        assert reg.get_by_trading_symbol("reliance", exchange="BSE", segment="BSE_EQ") == bse_eq
        assert reg.get_by_exchange_token("2885", exchange="NSE") == nse_eq

        # Ambiguous cross-exchange instrument_key
        same_key_bse = _spot(
            "SHARED|1", exchange="BSE", segment="BSE_EQ", symbol="SYM_B", token="11"
        )
        same_key_nse = _spot(
            "SHARED|1", exchange="NSE", segment="NSE_EQ", symbol="SYM_N", token="12"
        )
        reg.ingest([same_key_bse, same_key_nse])
        with pytest.raises(AmbiguousInstrumentError):
            reg.get_by_instrument_key("SHARED|1")
        assert reg.get_by_instrument_key("SHARED|1", exchange="NSE") == same_key_nse

        # Option contract resolution normalizes numeric strike equality & underlying alias
        resolved_ce = reg.resolve_option_contract(
            underlying="nifty",
            expiration_date="2026-03-26",
            strike_price="24000",
            option_type=OptionType.CALL,
        )
        assert resolved_ce == ce_active
        assert (
            reg.resolve_option_contract(
                underlying="NSE_INDEX|Nifty 50",
                expiration_date=date(2026, 3, 26),
                strike_price=Decimal("24000.000"),
                option_type="CALL",
            )
            == ce_active
        )

        # Inactive / expired options hidden unless include_inactive=True
        with pytest.raises(SymbolNotFoundError, match="inactive or expired"):
            reg.resolve_option_contract(
                underlying="NIFTY",
                expiration_date=date(2026, 2, 26),
                strike_price=24000,
                option_type=OptionType.CALL,
            )
        assert (
            reg.resolve_option_contract(
                underlying="NIFTY",
                expiration_date=date(2026, 2, 26),
                strike_price=24000,
                option_type=OptionType.CALL,
                include_inactive=True,
            )
            == ce_expired
        )
        with pytest.raises(SymbolNotFoundError, match="inactive or expired"):
            reg.resolve_option_contract(
                underlying="NIFTY",
                expiration_date=date(2026, 3, 26),
                strike_price=24000,
                option_type=OptionType.PUT,
            )

        with pytest.raises(SymbolNotFoundError, match="inactive or expired"):
            reg.resolve_option_contract(
                underlying="NIFTY",
                expiration_date=date(2026, 3, 26),
                strike_price=24500,
                option_type=OptionType.PUT,
            )
        assert (
            reg.resolve_option_contract(
                underlying="NIFTY",
                expiration_date=date(2026, 3, 26),
                strike_price=24500,
                option_type=OptionType.PUT,
                include_inactive=True,
            )
            == pe_unknown
        )

        # Past-expiry guard via reference_date even if record status was marked ACTIVE
        with pytest.raises(SymbolNotFoundError, match="inactive or expired"):
            reg.resolve_option_contract(
                underlying="NIFTY",
                expiration_date=date(2026, 3, 26),
                strike_price=24000,
                option_type=OptionType.CALL,
                reference_date=date(2026, 3, 27),
            )
        assert (
            reg.resolve_option_contract(
                underlying="NIFTY",
                expiration_date=date(2026, 3, 26),
                strike_price=24000,
                option_type=OptionType.CALL,
                reference_date=date(2026, 3, 26),
            )
            == ce_active
        )

        # Indexed filtering returns deterministic order
        found = reg.find_instruments(
            underlying="NIFTY",
            instrument_kind=InstrumentKind.OPTION,
            include_inactive=True,
        )
        assert found == (ce_expired, ce_active, pe_suspended, pe_unknown)
        assert reg.find_instruments(
            underlying="NIFTY",
            instrument_kind=InstrumentKind.OPTION,
            include_inactive=False,
        ) == (ce_active,)

        # Invalid lookup params raise DomainValidationError
        with pytest.raises(DomainValidationError):
            reg.get_by_trading_symbol("   ")
        with pytest.raises(DomainValidationError):
            reg.resolve_option_contract(
                underlying="NIFTY",
                expiration_date="2026-03-26",
                strike_price=-100,
                option_type=OptionType.CALL,
            )

    def test_thread_safe_concurrent_reads_and_replacements(self) -> None:
        reg = InstrumentRegistry()
        batch_a = [
            _opt(key=f"NSE_FO|{i}", token=str(i), strike=Decimal(23000 + i * 50))
            for i in range(1, 21)
        ]
        batch_b = [
            _opt(key=f"NSE_FO|{i}", token=str(i), strike=Decimal(23000 + i * 50))
            for i in range(1, 21)
        ]
        reg.replace_all(batch_a)

        def _worker(idx: int) -> CanonicalInstrumentRecord:
            if idx % 5 == 0:
                reg.replace_all(batch_b)
            return reg.get_by_instrument_key("NSE_FO|10", exchange="NSE")

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(30)))
        assert all(r.strike_price == Decimal("23500") for r in results)

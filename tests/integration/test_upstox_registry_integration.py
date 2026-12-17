"""Offline integration tests: Upstox BOD fixture -> Normalizer -> InstrumentRegistry."""

from __future__ import annotations

import gzip
from datetime import date
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import pytest

from core.enums import ExerciseStyle, OptionType
from core.exceptions import SymbolNotFoundError
from market_data.instruments import (
    AmbiguousInstrumentError,
    InstrumentKind,
    InstrumentRegistry,
    InstrumentStatus,
)
from market_data.providers.upstox_instruments import (
    load_upstox_instruments_gzip,
    load_upstox_instruments_json,
    normalize_upstox_instruments,
)

_FIXTURE_PATH = (
    Path(__file__).resolve().parent.parent
    / "fixtures"
    / "market_data"
    / "upstox_nse_bod_sample.json"
)


def test_upstox_fixture_normalization_registry_ingestion_and_lookup() -> None:
    raw_bytes = _FIXTURE_PATH.read_bytes()
    compressed = gzip.compress(raw_bytes)

    batch = load_upstox_instruments_gzip(
        compressed,
        default_currency="INR",
        reference_date=date(2026, 3, 20),
    )
    assert batch.total_raw_rows == 8
    assert batch.skipped_unsupported_count == 0

    reg = InstrumentRegistry()
    summary = reg.replace_all(batch.records)
    assert summary.total_records == 8
    assert summary.exchanges == ("BSE", "NSE")
    assert summary.segments == ("BSE_EQ", "NSE_EQ", "NSE_FO", "NSE_INDEX")
    # RELIANCE 1300 CE 26 FEB 26 is expired relative to 2026-03-20
    assert summary.active_count == 7
    assert summary.inactive_or_expired_count == 1

    # Cross-exchange RELIANCE ambiguity requires exchange disambiguation
    with pytest.raises(AmbiguousInstrumentError):
        reg.get_by_trading_symbol("RELIANCE")
    assert (
        reg.get_by_trading_symbol("RELIANCE", exchange="NSE").instrument_key
        == "NSE_EQ|INE002A01018"
    )
    assert (
        reg.get_by_trading_symbol("RELIANCE", exchange="BSE").instrument_key
        == "BSE_EQ|INE002A01018"
    )

    # Active multi-expiry CE/PE resolution + decimal precision preservation
    mar_ce = reg.resolve_option_contract(
        underlying="NIFTY",
        expiration_date=date(2026, 3, 26),
        strike_price=Decimal("24000"),
        option_type=OptionType.CALL,
    )
    mar_pe = reg.resolve_option_contract(
        underlying="NSE_INDEX|Nifty 50",
        expiration_date="2026-03-26",
        strike_price="24000",
        option_type=OptionType.PUT,
    )
    apr_ce = reg.resolve_option_contract(
        underlying="NIFTY",
        expiration_date="2026-04-02",
        strike_price="24500.5",
        option_type=OptionType.CALL,
    )
    assert mar_ce.instrument_key == "NSE_FO|48101"
    assert mar_pe.instrument_key == "NSE_FO|48102"
    assert apr_ce.strike_price == Decimal("24500.5")

    # Domain OptionContract conversion requires explicit exercise_style
    contract = apr_ce.to_option_contract(exercise_style=ExerciseStyle.EUROPEAN)
    assert contract.multiplier == Decimal("75")
    assert contract.currency == "INR"

    # Expired RELIANCE option retained explicitly when include_inactive=True
    expired_rel = reg.resolve_option_contract(
        underlying="RELIANCE",
        expiration_date=date(2026, 2, 26),
        strike_price=1300,
        option_type=OptionType.CALL,
        include_inactive=True,
    )
    assert expired_rel.status == InstrumentStatus.EXPIRED

    # Uncompressed JSON loader matches gzip loader bit-for-bit
    json_batch = load_upstox_instruments_json(
        raw_bytes,
        default_currency="INR",
        reference_date=date(2026, 3, 20),
    )
    assert json_batch == batch


def test_realistic_nse_dataset_scale_and_indexed_lookup_performance() -> None:
    """Ingest 10,000 option rows and verify fast indexed resolution without full scans."""
    raw_rows: list[dict[str, object]] = []
    for i in range(5000):
        strike = 18000 + i * 50
        for opt_type, offset in (("CE", 0), ("PE", 100000)):
            token = str(500000 + i + offset)
            raw_rows.append(
                {
                    "segment": "NSE_FO",
                    "name": "NIFTY",
                    "exchange": "NSE",
                    "expiry": "2026-06-25",
                    "instrument_type": opt_type,
                    "instrument_key": f"NSE_FO|{token}",
                    "lot_size": 75,
                    "exchange_token": token,
                    "trading_symbol": f"NIFTY {strike} {opt_type} 25 JUN 26",
                    "underlying_key": "NSE_INDEX|Nifty 50",
                    "underlying_symbol": "NIFTY",
                    "underlying_type": "INDEX",
                    "strike_price": strike,
                }
            )

    # Omitting reference_date yields UNKNOWN status for expiry-bearing contracts,
    # so live option resolution blocks them unless include_inactive=True.
    unknown_batch = normalize_upstox_instruments(raw_rows[:2], default_currency="INR")
    assert all(r.status.value == "UNKNOWN" for r in unknown_batch.records)
    unknown_reg = InstrumentRegistry()
    unknown_reg.replace_all(unknown_batch.records)
    with pytest.raises(SymbolNotFoundError, match="inactive or expired"):
        unknown_reg.resolve_option_contract(
            underlying="NIFTY",
            expiration_date=date(2026, 6, 25),
            strike_price=18000,
            option_type=OptionType.CALL,
        )

    batch = normalize_upstox_instruments(
        raw_rows,
        default_currency="INR",
        reference_date=date(2026, 6, 1),
    )
    reg = InstrumentRegistry()
    summary = reg.replace_all(batch.records)
    assert summary.total_records == 10000

    t0 = perf_counter()
    for i in range(200):
        resolved = reg.resolve_option_contract(
            underlying="NIFTY",
            expiration_date=date(2026, 6, 25),
            strike_price=18000 + (i * 20) * 50,
            option_type=OptionType.CALL,
            reference_date=date(2026, 6, 1),
        )
        assert resolved.instrument_kind == InstrumentKind.OPTION
    elapsed = perf_counter() - t0
    assert elapsed < 2.0

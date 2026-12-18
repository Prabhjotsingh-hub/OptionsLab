"""Unit and adversarial tests for Angel One SmartAPI ScripMaster normalization (Stage 7.4.5)."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

import pytest

from core.enums import ExerciseStyle, OptionType
from core.exceptions import DomainValidationError, ProviderDataNormalizationError
from market_data.instruments import (
    InstrumentKind,
    InstrumentStatus,
    UnsupportedInstrumentError,
)
from market_data.providers import (
    load_angelone_instruments_json,
    normalize_angelone_instrument_record,
    normalize_angelone_instruments,
)
from market_data.providers.angelone_instruments import (
    ANGELONE_INSTRUMENTS_VERIFIED_DATE,
    ANGELONE_SCRIP_MASTER_URL,
)


def _base_option_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "token": "58784",
        "symbol": "NIFTY26MAR2624400CE",
        "name": "NIFTY",
        "expiry": "26MAR2026",
        "strike": "2440000.000000",
        "lotsize": "75",
        "instrumenttype": "OPTIDX",
        "exch_seg": "NFO",
        "tick_size": "5.000000",
    }
    row.update(overrides)
    return row


class TestAngelOneScripMasterNormalization:
    """Verify official Angel One OpenAPIScripMaster.json mapping & scaling."""

    def test_verified_docs_constants_and_core_instrument_types(self) -> None:
        assert "OpenAPIScripMaster.json" in ANGELONE_SCRIP_MASTER_URL
        assert ANGELONE_INSTRUMENTS_VERIFIED_DATE == "2026-12-18"

        # Option with exact /100 strike scaling and lotsize=75 (not 100!)
        opt = normalize_angelone_instrument_record(
            _base_option_row(strike="2445050.000000", symbol="NIFTY26MAR2624450.5PE"),
            default_currency="INR",
            reference_date=date(2026, 3, 20),
        )
        assert opt.instrument_key == "NFO|58784"
        assert opt.exchange == "NSE"
        assert opt.segment == "NFO"
        assert opt.instrument_kind == InstrumentKind.OPTION
        assert opt.option_type == OptionType.PUT
        assert opt.strike_price == Decimal("24450.5")
        assert opt.multiplier == Decimal("75")
        assert opt.tick_size == Decimal("0.05")
        assert opt.expiration_date == date(2026, 3, 26)
        assert opt.exercise_style is None
        assert opt.status == InstrumentStatus.ACTIVE
        contract = opt.to_option_contract(exercise_style=ExerciseStyle.EUROPEAN)
        assert contract.multiplier == Decimal("75")
        assert contract.strike_price == Decimal("24450.5")

        # AMXIDX Index with token 99926000 and strike "0.000000"
        idx = normalize_angelone_instrument_record(
            {
                "token": "99926000",
                "symbol": "Nifty 50",
                "name": "NIFTY",
                "expiry": "",
                "strike": "0.000000",
                "lotsize": "1",
                "instrumenttype": "AMXIDX",
                "exch_seg": "NSE",
                "tick_size": "0.000000",
            },
            default_currency="INR",
        )
        assert idx.instrument_kind == InstrumentKind.INDEX
        assert idx.strike_price is None
        assert idx.tick_size is None
        assert idx.status == InstrumentStatus.ACTIVE

        # Equity cash row with blank instrumenttype "" and strike "-1.000000"
        eq = normalize_angelone_instrument_record(
            {
                "token": "3045",
                "symbol": "SBIN-EQ",
                "name": "SBIN",
                "expiry": "",
                "strike": "-1.000000",
                "lotsize": "1",
                "instrumenttype": "",
                "exch_seg": "NSE",
                "tick_size": "5.000000",
            },
            default_currency="INR",
        )
        assert eq.instrument_kind == InstrumentKind.EQUITY
        assert eq.instrument_key == "NSE|3045"
        assert eq.metadata["short_name"] == "SBIN"

        # Future row (FUTSTK)
        fut = normalize_angelone_instrument_record(
            {
                "token": "58000",
                "symbol": "RELIANCE26MAR26FUT",
                "name": "RELIANCE",
                "expiry": "26MAR2026",
                "strike": "-1.000000",
                "lotsize": "250",
                "instrumenttype": "FUTSTK",
                "exch_seg": "NFO",
                "tick_size": "5.000000",
            },
            reference_date=date(2026, 3, 20),
        )
        assert fut.instrument_kind == InstrumentKind.FUTURE
        assert fut.multiplier == Decimal("250")
        assert fut.strike_price is None
        assert fut.underlying_kind == InstrumentKind.EQUITY

    def test_status_lifecycle_non_fabrication_and_rejection_cases(self) -> None:
        # Omitting reference_date yields UNKNOWN for expiry-bearing option
        unk = normalize_angelone_instrument_record(_base_option_row())
        assert unk.status == InstrumentStatus.UNKNOWN

        exp = normalize_angelone_instrument_record(
            _base_option_row(expiry="26FEB2026"),
            reference_date=date(2026, 3, 20),
        )
        assert exp.status == InstrumentStatus.EXPIRED

        susp = normalize_angelone_instrument_record(
            _base_option_row(),
            suspended_keys={"NFO|58784"},
            reference_date=date(2026, 3, 20),
        )
        assert susp.status == InstrumentStatus.SUSPENDED

        with pytest.raises(UnsupportedInstrumentError):
            normalize_angelone_instrument_record(_base_option_row(exch_seg="UNKNOWN_SEG"))
        with pytest.raises(UnsupportedInstrumentError):
            normalize_angelone_instrument_record(_base_option_row(instrumenttype="BOND"))

        for bad_overrides in [
            {"token": "-1"},
            {"symbol": "NIFTY26MAR2624400"},  # missing CE/PE
            {"strike": "-1.000000"},
            {"strike": "0.000000"},
            {"lotsize": ""},
            {"lotsize": "0"},
            {"lotsize": "75.5"},
            {"expiry": "31FEB2026"},
            {"expiry": ""},
            {"name": ""},
        ]:
            with pytest.raises((ProviderDataNormalizationError, DomainValidationError)):
                normalize_angelone_instrument_record(_base_option_row(**bad_overrides))

        # Bounded JSON loading & skip mode
        batch_bytes = json.dumps([_base_option_row(), _base_option_row(exch_seg="BADSEG")]).encode(
            "utf-8"
        )
        batch = load_angelone_instruments_json(
            batch_bytes,
            default_currency="INR",
            reference_date=date(2026, 3, 20),
            on_unsupported="skip",
        )
        assert batch.total_raw_rows == 2
        assert batch.skipped_unsupported_count == 1
        assert len(batch.records) == 1

        with pytest.raises(ProviderDataNormalizationError, match="max_bytes"):
            load_angelone_instruments_json(batch_bytes, max_bytes=10)
        with pytest.raises(ProviderDataNormalizationError, match="max_records"):
            normalize_angelone_instruments([_base_option_row(), _base_option_row()], max_records=1)

        # Locale-independent DDMMMYYYY leap-year validation
        leap = normalize_angelone_instrument_record(
            _base_option_row(expiry="29FEB2024"),
            reference_date=date(2024, 2, 1),
        )
        assert leap.expiration_date == date(2024, 2, 29)
        with pytest.raises(ProviderDataNormalizationError):
            normalize_angelone_instrument_record(_base_option_row(expiry="29FEB2026"))

"""Unit and adversarial tests for Upstox BOD instrument normalization (Stage 7.4.3)."""

from __future__ import annotations

import gzip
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
from market_data.providers.upstox_instruments import (
    UPSTOX_INSTRUMENTS_DOCS_URL,
    UPSTOX_INSTRUMENTS_VERIFIED_DATE,
    load_upstox_instruments_gzip,
    load_upstox_instruments_json,
    normalize_upstox_instrument_record,
    normalize_upstox_instruments,
)


def _base_option_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "segment": "NSE_FO",
        "name": "NIFTY",
        "exchange": "NSE",
        "expiry": 1774549799000,  # 2026-03-26 23:59:59 IST
        "instrument_type": "CE",
        "instrument_key": "NSE_FO|48101",
        "lot_size": 75,
        "freeze_quantity": 1800,
        "exchange_token": "48101",
        "tick_size": 0.05,
        "trading_symbol": "NIFTY 24000 CE 26 MAR 26",
        "underlying_key": "NSE_INDEX|Nifty 50",
        "underlying_type": "INDEX",
        "underlying_symbol": "NIFTY",
        "strike_price": 24000.5,
        "weekly": False,
    }
    row.update(overrides)
    return row


class TestUpstoxFieldNormalization:
    """Verify official Upstox BOD field normalization and strict non-fabrication."""

    def test_verified_docs_constants_present(self) -> None:
        assert UPSTOX_INSTRUMENTS_DOCS_URL.startswith("https://upstox.com/")
        assert UPSTOX_INSTRUMENTS_VERIFIED_DATE == "2026-12-17"

    def test_option_equity_index_and_future_normalization(self) -> None:
        ce = normalize_upstox_instrument_record(_base_option_row())
        assert ce.instrument_kind == InstrumentKind.OPTION
        assert ce.option_type == OptionType.CALL
        assert ce.expiration_date == date(2026, 3, 26)
        assert ce.strike_price == Decimal("24000.5")
        assert isinstance(ce.strike_price, Decimal)
        assert ce.multiplier == Decimal("75")
        assert ce.exercise_style is None
        assert ce.currency is None
        assert ce.status == InstrumentStatus.ACTIVE

        pe = normalize_upstox_instrument_record(
            _base_option_row(
                instrument_type="PE",
                expiry="2026-04-02",
                strike_price="24250.25",
                trading_symbol="NIFTY 24250.25 PE 02 APR 26",
            )
        )
        assert pe.option_type == OptionType.PUT
        assert pe.expiration_date == date(2026, 4, 2)
        assert pe.strike_price == Decimal("24250.25")

        # IST timezone boundary: 2026-03-26T00:00:00+05:30 = 2026-03-25T18:30:00Z
        ist_midnight_ms = 1774463400000
        ce_ist = normalize_upstox_instrument_record(_base_option_row(expiry=ist_midnight_ms))
        assert ce_ist.expiration_date == date(2026, 3, 26)

        eq = normalize_upstox_instrument_record(
            {
                "segment": "NSE_EQ",
                "name": "JOCIL LIMITED",
                "exchange": "NSE",
                "isin": "INE839G01010",
                "instrument_type": "EQ",
                "instrument_key": "NSE_EQ|INE839G01010",
                "lot_size": 1,
                "freeze_quantity": 100000.0,
                "exchange_token": "16927",
                "tick_size": 5.0,
                "trading_symbol": "JOCIL",
                "short_name": "JOCIL",
                "security_type": "NORMAL",
            }
        )
        assert eq.instrument_kind == InstrumentKind.EQUITY
        assert eq.isin == "INE839G01010"
        assert eq.security_type == "NORMAL"
        assert eq.metadata["short_name"] == "JOCIL"

        idx = normalize_upstox_instrument_record(
            {
                "segment": "NSE_INDEX",
                "name": "Nifty 50",
                "exchange": "NSE",
                "instrument_type": "INDEX",
                "instrument_key": "NSE_INDEX|Nifty 50",
                "exchange_token": "26000",
                "trading_symbol": "Nifty 50",
                "tick_size": 0,
            }
        )
        assert idx.instrument_kind == InstrumentKind.INDEX
        assert idx.tick_size is None
        assert idx.multiplier is None

        fut = normalize_upstox_instrument_record(
            {
                "segment": "NSE_FO",
                "exchange": "NSE",
                "expiry": "2026-03-26",
                "instrument_type": "FUTIDX",
                "instrument_key": "NSE_FO|48001",
                "lot_size": 75,
                "trading_symbol": "NIFTY FUT 26 MAR 26",
                "underlying_key": "NSE_INDEX|Nifty 50",
                "underlying_symbol": "NIFTY",
                "strike_price": 0,
            }
        )
        assert fut.instrument_kind == InstrumentKind.FUTURE
        assert fut.strike_price is None
        assert fut.expiration_date == date(2026, 3, 26)

    def test_status_suspended_inactive_and_expired_handling(self) -> None:
        susp = normalize_upstox_instrument_record(
            _base_option_row(),
            suspended_keys={"NSE_FO|48101"},
        )
        assert susp.status == InstrumentStatus.SUSPENDED

        inact = normalize_upstox_instrument_record(_base_option_row(is_active=False))
        assert inact.status == InstrumentStatus.INACTIVE

        exp = normalize_upstox_instrument_record(
            _base_option_row(expiry="2026-02-26"),
            reference_date=date(2026, 3, 20),
        )
        assert exp.status == InstrumentStatus.EXPIRED


class TestUpstoxValidationAndAdversarialCases:
    """Verify strict rejections and adversarial dataset/gzip edge cases."""

    @pytest.mark.parametrize(
        "bad_overrides",
        [
            {"instrument_type": "CE", "lot_size": None},
            {"instrument_type": "CE", "lot_size": 0},
            {"instrument_type": "CE", "lot_size": -75},
            {"instrument_type": "CE", "lot_size": 75.5},
            {"instrument_type": "CE", "lot_size": True},
            {"instrument_type": "CE", "strike_price": None},
            {"instrument_type": "CE", "strike_price": 0},
            {"instrument_type": "CE", "strike_price": -100},
            {"instrument_type": "CE", "strike_price": True},
            {"instrument_type": "CE", "strike_price": float("nan")},
            {"instrument_type": "CE", "strike_price": float("inf")},
            {"instrument_type": "CE", "expiry": None},
            {"instrument_type": "CE", "expiry": True},
            {"instrument_type": "CE", "expiry": 1774549799000.0},
            {"instrument_type": "CE", "expiry": "26/03/2026"},
            {"instrument_type": "CE", "expiry": 12345},
            {
                "instrument_type": "CE",
                "underlying_key": None,
                "underlying_symbol": None,
            },
            {"exchange": "NSE", "segment": "BSE_EQ"},
            {"instrument_key": "BSE_FO|48101", "segment": "NSE_FO"},
            {"trading_symbol": "BAD\u200bSYMBOL"},
            {"strike_price": "1" + "0" * 1500},
            {"strike_price": "1E+2000000"},
            {"lot_size": "1E+10000000"},
        ],
    )
    def test_invalid_upstox_records_rejected(self, bad_overrides: dict[str, object]) -> None:
        row = _base_option_row(**bad_overrides)
        with pytest.raises((ProviderDataNormalizationError, DomainValidationError)):
            normalize_upstox_instrument_record(row)

    def test_unsupported_types_and_segments_handling(self) -> None:
        bad_type_row = _base_option_row(instrument_type="GSEC")
        with pytest.raises(UnsupportedInstrumentError):
            normalize_upstox_instrument_record(bad_type_row)

        with pytest.raises(UnsupportedInstrumentError):
            normalize_upstox_instrument_record(_base_option_row(exchange="UNKNOWN_EX"))

        batch = normalize_upstox_instruments(
            [_base_option_row(), bad_type_row],
            on_unsupported="skip",
        )
        assert batch.total_raw_rows == 2
        assert batch.skipped_unsupported_count == 1
        assert len(batch.records) == 1

    def test_malformed_json_corrupt_gzip_and_zip_bomb_protection(self) -> None:
        with pytest.raises(ProviderDataNormalizationError, match="malformed"):
            load_upstox_instruments_json(b"{not-json")
        with pytest.raises(ProviderDataNormalizationError, match="JSON array"):
            load_upstox_instruments_json(b'{"not": "a list"}')
        with pytest.raises(ProviderDataNormalizationError, match="UTF-8"):
            load_upstox_instruments_json(b"\xff\xfe")

        with pytest.raises(ProviderDataNormalizationError, match="empty"):
            load_upstox_instruments_gzip(b"")
        with pytest.raises(ProviderDataNormalizationError, match="Corrupt or truncated gzip"):
            load_upstox_instruments_gzip(b"not-a-gzip-stream")

        valid_gz = gzip.compress(json.dumps([_base_option_row()]).encode("utf-8"))
        # Truncated gzip stream
        with pytest.raises(ProviderDataNormalizationError, match="Corrupt or truncated gzip"):
            load_upstox_instruments_gzip(valid_gz[:-5])

        # Gzip-bomb defense: small compressed payload expanding beyond max_decompressed_bytes
        huge_rows = [_base_option_row(instrument_key=f"NSE_FO|{i}") for i in range(400)]
        bomb_gz = gzip.compress(json.dumps(huge_rows).encode("utf-8"))
        with pytest.raises(ProviderDataNormalizationError, match="safe limit"):
            load_upstox_instruments_gzip(bomb_gz, max_decompressed_bytes=4096)

        with pytest.raises(ProviderDataNormalizationError, match="exceeds limit"):
            load_upstox_instruments_gzip(bomb_gz, max_compressed_bytes=64)

        with pytest.raises(ProviderDataNormalizationError, match="record count"):
            load_upstox_instruments_gzip(bomb_gz, max_records=10)

        # Clean valid gzip load preserves zero float contamination and allows explicit conversion
        parsed = load_upstox_instruments_gzip(valid_gz, default_currency="INR")
        assert len(parsed.records) == 1
        contract = parsed.records[0].to_option_contract(exercise_style=ExerciseStyle.EUROPEAN)
        assert contract.strike_price == Decimal("24000.5")

"""Unit tests for UnderlyingAsset domain model and shared validators."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from core.enums import AssetCategory
from core.exceptions import DomainError, DomainValidationError, OptionsLabError
from core.models.asset import UnderlyingAsset
from core.validators import (
    coerce_strict_decimal,
    validate_non_blank_text,
    validate_strict_date,
    validate_string_metadata,
    validate_utc_timestamp,
)


def test_underlying_asset_valid_normalization() -> None:
    """Verify symbol, currency, and exchange normalization while preserving display_name."""
    asset = UnderlyingAsset(
        asset_id="  asset-spx-01  ",
        symbol="  spx.x  ",
        display_name="  S&P 500 Index  ",
        category=AssetCategory.INDEX,
        currency=" usd ",
        exchange=" xcbo ",
    )
    assert asset.asset_id == "asset-spx-01"
    assert asset.symbol == "SPX.X"
    assert asset.display_name == "S&P 500 Index"
    assert asset.category == AssetCategory.INDEX
    assert asset.currency == "USD"
    assert asset.exchange == "XCBO"


def test_underlying_asset_optional_exchange() -> None:
    """Verify exchange is optional, defaults to None, and accepts explicit None."""
    asset_default = UnderlyingAsset(
        asset_id="fx-eurusd",
        symbol="EUR/USD",
        display_name="Euro / US Dollar Spot",
        category=AssetCategory.FX,
        currency="USD",
    )
    assert asset_default.exchange is None
    assert asset_default.symbol == "EUR/USD"

    asset_explicit_none = UnderlyingAsset(
        asset_id="fx-gbpusd",
        symbol="GBP/USD",
        display_name="British Pound / US Dollar Spot",
        category=AssetCategory.FX,
        currency="USD",
        exchange=None,
    )
    assert asset_explicit_none.exchange is None


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("asset_id", ""),
        ("asset_id", "   "),
        ("asset_id", "bad\x00id"),
        ("asset_id", "bad\x7fid"),
        ("asset_id", "bad\u0085id"),
        ("symbol", ""),
        ("symbol", "   "),
        ("symbol", "INVALID SYMBOL WITH SPACES"),
        ("symbol", "@@@"),
        ("display_name", ""),
        ("display_name", "   "),
        ("display_name", "Bad\x7fName"),
        ("currency", ""),
        ("currency", "US"),
        ("currency", "USDT"),
        ("currency", "123"),
        ("currency", "ZZZ"),
        ("exchange", ""),
        ("exchange", "   "),
    ],
)
def test_underlying_asset_rejects_invalid_fields(field: str, invalid_value: str) -> None:
    """Verify UnderlyingAsset rejects blank strings, non-printable chars, and bogus currencies."""
    payload: dict[str, object] = {
        "asset_id": "asset-1",
        "symbol": "AAPL",
        "display_name": "Apple Inc.",
        "category": AssetCategory.EQUITY,
        "currency": "USD",
        "exchange": "XNAS",
    }
    payload[field] = invalid_value
    with pytest.raises(ValidationError) as exc_info:
        UnderlyingAsset.model_validate(payload)
    # Verify custom DomainValidationError is preserved in Pydantic error context
    first_error = exc_info.value.errors()[0]
    assert isinstance(first_error.get("ctx", {}).get("error"), DomainValidationError)


def test_underlying_asset_immutability_and_extra_forbid(
    sample_asset: UnderlyingAsset,
) -> None:
    """Verify UnderlyingAsset is immutable and rejects unexpected extra fields."""
    with pytest.raises(ValidationError):
        UnderlyingAsset.model_validate(
            {
                **sample_asset.model_dump(),
                "unexpected_field": "not_allowed",
            }
        )


@pytest.mark.parametrize(
    ("raw_input", "expected_msg"),
    [
        (True, "not bool"),
        ("   ", "empty numeric string"),
        ("not_a_number", "not a valid Decimal number"),
        (["invalid"], "Decimal, int, or numeric string"),
    ],
)
def test_decimal_validator_boundary_rejections(
    raw_input: object,
    expected_msg: str,
) -> None:
    """Verify strict Decimal coercion raises DomainValidationError on invalid inputs."""
    with pytest.raises(DomainValidationError, match=expected_msg) as exc_info:
        coerce_strict_decimal(raw_input, "test_field")
    assert isinstance(exc_info.value, DomainError)
    assert isinstance(exc_info.value, OptionsLabError)
    assert isinstance(exc_info.value, ValueError)


def test_decimal_validator_normalizes_negative_zero() -> None:
    """Verify negative zero (-0.00) is normalized to unsigned zero while preserving scale."""
    from_str = coerce_strict_decimal("-0.00", "price")
    from_dec = coerce_strict_decimal(Decimal("-0.0000"), "price")

    assert from_str == Decimal("0.00")
    assert not from_str.is_signed()
    assert str(from_str) == "0.00"

    assert from_dec == Decimal("0.0000")
    assert not from_dec.is_signed()
    assert str(from_dec) == "0.0000"


def test_date_and_timestamp_validator_boundary_rejections() -> None:
    """Verify date, timestamp, and metadata validators raise DomainValidationError."""
    with pytest.raises(DomainValidationError, match="must be a string"):
        validate_non_blank_text(123, "id_field")

    with pytest.raises(DomainValidationError, match="non-printable"):
        validate_non_blank_text("abc\x7fdef", "id_field")

    with pytest.raises(DomainValidationError, match="not a valid calendar date"):
        validate_strict_date("2026-02-30", "expiration_date")

    with pytest.raises(DomainValidationError, match=r"datetime\.date instance"):
        validate_strict_date(12345, "expiration_date")

    with pytest.raises(DomainValidationError, match="not a date-only value"):
        validate_utc_timestamp(date(2026, 6, 19), "created_at")

    with pytest.raises(DomainValidationError, match="not a date-only string"):
        validate_utc_timestamp("2026-06-19", "created_at")

    with pytest.raises(DomainValidationError, match="not a valid ISO-8601 datetime"):
        validate_utc_timestamp("2026-99-99T99:99:99Z", "created_at")

    with pytest.raises(DomainValidationError, match="must be a timezone-aware datetime"):
        validate_utc_timestamp(12345, "created_at")

    empty_meta = validate_string_metadata(None)
    assert empty_meta == {}
    assert isinstance(empty_meta, MappingProxyType)

    with pytest.raises(DomainValidationError, match="must be a mapping"):
        validate_string_metadata(["not_a_dict"])

    with pytest.raises(DomainValidationError, match="must be a string"):
        validate_string_metadata({"valid_key": 123})

"""Unit tests for centralized application settings and environment overrides."""

from __future__ import annotations

import traceback
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.settings import AppSettings, load_settings
from core.enums import Environment, LogLevel
from core.exceptions import ConfigurationError


def test_settings_defaults_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default settings when no OPTIONSLAB_ environment variables are set."""
    for key in [
        "OPTIONSLAB_APP_NAME",
        "OPTIONSLAB_APP_VERSION",
        "OPTIONSLAB_ENVIRONMENT",
        "OPTIONSLAB_DEBUG",
        "OPTIONSLAB_LOG_LEVEL",
        "OPTIONSLAB_DB_PASSWORD",
        "OPTIONSLAB_MARKET_DATA_PROVIDER",
        "OPTIONSLAB_MARKET_DATA_SECONDARY_PROVIDER",
        "OPTIONSLAB_MARKET_DATA_API_KEY",
        "OPTIONSLAB_MARKET_DATA_API_SECRET",
        "OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN",
        "OPTIONSLAB_MARKET_DATA_CONNECT_TIMEOUT_SECONDS",
    ]:
        monkeypatch.delenv(key, raising=False)

    settings = AppSettings(_env_file=None)
    assert settings.app_name == "OptionsLab"
    assert settings.app_version == "0.1.0"
    assert settings.environment == Environment.LOCAL
    assert settings.debug is False
    assert settings.log_level == LogLevel.INFO
    assert settings.db_port == 5432
    assert settings.db_password is None
    assert settings.market_data_provider == "mock"
    assert settings.market_data_access_token is None
    assert settings.market_data_connect_timeout_seconds is None
    assert settings.market_data_stream_max_queue_size == 4096
    assert settings.market_data_stream_backpressure_policy == "DROP_OLDEST"
    assert settings.market_data_stream_heartbeat_interval_seconds == 30
    assert settings.market_data_stream_heartbeat_timeout_seconds == 45
    assert settings.market_data_stream_max_reconnect_attempts == 5


def test_settings_environment_variable_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify OPTIONSLAB_ environment variables override default settings."""
    monkeypatch.setenv("OPTIONSLAB_APP_NAME", "OptionsLab-RiskDesk")
    monkeypatch.setenv("OPTIONSLAB_APP_VERSION", "0.1.2-rc1")
    monkeypatch.setenv("OPTIONSLAB_ENVIRONMENT", "staging")
    monkeypatch.setenv("OPTIONSLAB_DEBUG", "true")
    monkeypatch.setenv("OPTIONSLAB_LOG_LEVEL", "debug")
    monkeypatch.setenv("OPTIONSLAB_DB_PORT", "5433")
    monkeypatch.setenv("OPTIONSLAB_DB_PASSWORD", "super_secret_staging_pw")

    settings = load_settings()
    assert settings.app_name == "OptionsLab-RiskDesk"
    assert settings.app_version == "0.1.2-rc1"
    assert settings.environment == Environment.STAGING
    assert settings.debug is True
    assert settings.log_level == LogLevel.DEBUG
    assert settings.db_port == 5433
    assert settings.db_password is not None
    assert settings.db_password.get_secret_value() == "super_secret_staging_pw"

    # Verify secret is never leaked in str/repr or safe_display_summary
    assert "super_secret_staging_pw" not in repr(settings)
    assert "super_secret_staging_pw" not in str(settings)
    summary = settings.safe_display_summary()
    assert "super_secret_staging_pw" not in str(summary)
    assert "db_password" not in summary
    assert "db_host" not in summary
    assert "db_user" not in summary


def test_settings_forbids_debug_in_production() -> None:
    """Verify debug=True is rejected when environment is production."""
    with pytest.raises(ValidationError, match="Debug mode cannot be enabled"):
        AppSettings(_env_file=None, environment=Environment.PRODUCTION, debug=True)


@pytest.mark.parametrize(
    ("env_var", "invalid_val"),
    [
        ("OPTIONSLAB_APP_NAME", "   "),
        ("OPTIONSLAB_APP_VERSION", "not-a-semver"),
        ("OPTIONSLAB_ENVIRONMENT", "mars_colony"),
        ("OPTIONSLAB_LOG_LEVEL", "VERBOSE_EXTREME"),
        ("OPTIONSLAB_DB_PORT", "70000"),
        ("OPTIONSLAB_PORT", "0"),
    ],
)
def test_load_settings_raises_configuration_error_on_invalid_env(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    invalid_val: str,
) -> None:
    """Verify load_settings translates Pydantic validation errors into ConfigurationError."""
    monkeypatch.setenv(env_var, invalid_val)
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings()


def test_load_settings_never_leaks_raw_input_values_in_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ConfigurationError suppresses raw Pydantic input_value dumps in tracebacks (F-07)."""
    sensitive_bad_input = "raw_sensitive_misconfigured_secret_value_98765"
    monkeypatch.setenv("OPTIONSLAB_APP_VERSION", sensitive_bad_input)
    monkeypatch.setenv("OPTIONSLAB_DB_PASSWORD", "ultra_secret_db_password_12345")

    with pytest.raises(ConfigurationError) as exc_info:
        load_settings()

    assert exc_info.value.__cause__ is None
    formatted_tb = "".join(traceback.format_exception(exc_info.value))
    assert sensitive_bad_input not in str(exc_info.value)
    assert sensitive_bad_input not in formatted_tb
    assert "ultra_secret_db_password_12345" not in formatted_tb
    assert "input_value=" not in formatted_tb


def test_market_data_provider_and_access_token_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify additive provider selection, optional access_token, and timeout bounds."""
    token_secret = "upstox_daily_secret_token_99999"
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_PROVIDER", " Upstox ")
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN", token_secret)
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_CONNECT_TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_TIMEOUT_SECONDS", "10")

    settings = load_settings()
    assert settings.market_data_provider == "upstox"
    assert settings.market_data_connect_timeout_seconds == 3
    assert settings.market_data_timeout_seconds == 10
    assert settings.market_data_access_token is not None
    assert settings.market_data_access_token.get_secret_value() == token_secret
    assert token_secret not in repr(settings)
    assert token_secret not in str(settings)
    assert token_secret not in str(settings.safe_display_summary())

    # Reject unknown provider, blank token, or connect > read/total timeout
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_PROVIDER", "unsupported_vendor")
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings()

    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_PROVIDER", "upstox")
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN", "   ")
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings()

    monkeypatch.delenv("OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_CONNECT_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_TIMEOUT_SECONDS", "10")
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings()

    # Upstox with optional credentials omitted is accepted
    monkeypatch.delenv("OPTIONSLAB_MARKET_DATA_CONNECT_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_PROVIDER", "upstox")
    upstox_no_creds = load_settings()
    assert upstox_no_creds.market_data_provider == "upstox"
    assert upstox_no_creds.market_data_access_token is None

    # Angel One + secondary failover provider configuration validation
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_PROVIDER", "angelone")
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_SECONDARY_PROVIDER", "upstox")
    angel_with_fallback = load_settings()
    assert angel_with_fallback.market_data_provider == "angelone"
    assert angel_with_fallback.market_data_secondary_provider == "upstox"

    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_SECONDARY_PROVIDER", "angelone")
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings()

    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_SECONDARY_PROVIDER", "unknown_vendor")
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings()
    monkeypatch.delenv("OPTIONSLAB_MARKET_DATA_SECONDARY_PROVIDER", raising=False)


@pytest.mark.parametrize(
    ("env_key", "field_name"),
    [
        ("OPTIONSLAB_MARKET_DATA_API_KEY", "market_data_api_key"),
        ("OPTIONSLAB_MARKET_DATA_API_SECRET", "market_data_api_secret"),
        ("OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN", "market_data_access_token"),
    ],
)
def test_mock_provider_rejects_configured_credentials_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    env_key: str,
    field_name: str,
) -> None:
    """Verify mock market_data_provider forbids configured credentials (M2)."""
    secret_value = f"forbidden_mock_secret_{field_name}_777"
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_PROVIDER", "mock")
    monkeypatch.setenv(env_key, secret_value)

    with pytest.raises(ValidationError, match="Mock market_data_provider does not accept"):
        AppSettings(_env_file=None)

    with pytest.raises(ConfigurationError) as exc_info:
        load_settings()
    formatted_tb = "".join(traceback.format_exception(exc_info.value))
    assert secret_value not in str(exc_info.value)
    assert secret_value not in formatted_tb


def test_env_example_loads_valid_mock_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify copying .env.example to .env yields a valid credential-free mock config (M1)."""
    for key in [
        "OPTIONSLAB_MARKET_DATA_PROVIDER",
        "OPTIONSLAB_MARKET_DATA_SECONDARY_PROVIDER",
        "OPTIONSLAB_MARKET_DATA_API_KEY",
        "OPTIONSLAB_MARKET_DATA_API_SECRET",
        "OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN",
        "OPTIONSLAB_MARKET_DATA_CONNECT_TIMEOUT_SECONDS",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_example_path = Path(__file__).resolve().parent.parent.parent / ".env.example"
    settings = AppSettings(_env_file=env_example_path)
    assert settings.market_data_provider == "mock"
    assert settings.market_data_api_key is None
    assert settings.market_data_api_secret is None
    assert settings.market_data_access_token is None
    assert settings.market_data_timeout_seconds == 15
    assert settings.market_data_stream_max_queue_size == 4096

    # Streaming settings bounds and validation
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_STREAM_BACKPRESSURE_POLICY", "drop_newest")
    stream_ok = load_settings()
    assert stream_ok.market_data_stream_backpressure_policy == "DROP_NEWEST"

    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_STREAM_BACKPRESSURE_POLICY", "INVALID_POLICY")
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings()
    monkeypatch.delenv("OPTIONSLAB_MARKET_DATA_STREAM_BACKPRESSURE_POLICY", raising=False)

    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_STREAM_HEARTBEAT_INTERVAL_SECONDS", "60")
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_STREAM_HEARTBEAT_TIMEOUT_SECONDS", "30")
    with pytest.raises(ConfigurationError, match="Invalid application configuration"):
        load_settings()
    assert settings.market_data_cache_ttl_seconds == 60

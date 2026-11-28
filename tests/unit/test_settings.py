"""Unit tests for centralized application settings and environment overrides."""

from __future__ import annotations

import traceback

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

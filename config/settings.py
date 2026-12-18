"""Centralized environment-driven application settings for OptionsLab."""

from __future__ import annotations

import re

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.enums import Environment, LogLevel
from core.exceptions import ConfigurationError, DomainValidationError
from core.validators import validate_non_blank_text

_SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")
SUPPORTED_MARKET_DATA_PROVIDERS = ("mock", "upstox", "angelone")
SUPPORTED_STREAM_BACKPRESSURE_POLICIES = ("DROP_OLDEST", "DROP_NEWEST", "RAISE_OVERFLOW")


class AppSettings(BaseSettings):
    """Validated application and infrastructure settings loaded from environment variables.

    All environment variables use the `OPTIONSLAB_` prefix.
    Secrets (such as `db_password`) are stored as `SecretStr` and are strictly excluded
    from display summaries, string representations, and log outputs.
    """

    model_config = SettingsConfigDict(
        env_prefix="OPTIONSLAB_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
    )

    app_name: str = "OptionsLab"
    app_version: str = "0.1.0"
    environment: Environment = Environment.LOCAL
    debug: bool = False
    log_level: LogLevel = LogLevel.INFO

    # Database connection settings (configuration boundary only; no DB server required in Phase 1)
    db_host: str = "localhost"
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = "optionslab_local"
    db_user: str = "optionslab_user"
    db_password: SecretStr | None = None

    # Optional market-data provider configuration (Stage 7.3/7.4; mock/offline default)
    market_data_provider: str = "mock"
    market_data_secondary_provider: str | None = None
    market_data_api_key: SecretStr | None = None
    market_data_api_secret: SecretStr | None = None
    market_data_access_token: SecretStr | None = None
    market_data_connect_timeout_seconds: int | None = Field(default=None, ge=1, le=60)
    market_data_timeout_seconds: int = Field(default=15, ge=1, le=300)
    market_data_cache_ttl_seconds: int = Field(default=60, ge=1, le=86400)

    # Optional real-time WebSocket streaming configuration (Stage 7.4.6)
    market_data_stream_max_queue_size: int = Field(default=4096, ge=1, le=100_000)
    market_data_stream_backpressure_policy: str = "DROP_OLDEST"
    market_data_stream_heartbeat_interval_seconds: int = Field(default=30, ge=5, le=300)
    market_data_stream_heartbeat_timeout_seconds: int = Field(default=45, ge=5, le=600)
    market_data_stream_max_reconnect_attempts: int = Field(default=5, ge=0, le=50)

    # Optional runtime bind configuration
    host: str = "127.0.0.1"
    port: int = Field(default=8501, ge=1, le=65535)

    @field_validator("app_name", mode="before")
    @classmethod
    def _validate_app_name(cls, value: object) -> str:
        return validate_non_blank_text(value, "app_name")

    @field_validator("app_version", mode="before")
    @classmethod
    def _validate_app_version(cls, value: object) -> str:
        cleaned = validate_non_blank_text(value, "app_version")
        if not _SEMVER_PATTERN.match(cleaned):
            raise DomainValidationError(
                "app_version must follow semantic versioning (e.g., '0.1.0')."
            )
        return cleaned

    @field_validator("environment", mode="before")
    @classmethod
    def _normalize_environment(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("db_host", mode="before")
    @classmethod
    def _validate_db_host(cls, value: object) -> str:
        return validate_non_blank_text(value, "db_host")

    @field_validator("db_name", mode="before")
    @classmethod
    def _validate_db_name(cls, value: object) -> str:
        return validate_non_blank_text(value, "db_name")

    @field_validator("db_user", mode="before")
    @classmethod
    def _validate_db_user(cls, value: object) -> str:
        return validate_non_blank_text(value, "db_user")

    @field_validator("host", mode="before")
    @classmethod
    def _validate_host(cls, value: object) -> str:
        return validate_non_blank_text(value, "host")

    @field_validator("market_data_provider", mode="before")
    @classmethod
    def _validate_market_data_provider(cls, value: object) -> str:
        cleaned = validate_non_blank_text(value, "market_data_provider").lower()
        if cleaned not in SUPPORTED_MARKET_DATA_PROVIDERS:
            supported = ", ".join(SUPPORTED_MARKET_DATA_PROVIDERS)
            raise DomainValidationError(
                f"Unsupported market_data_provider '{cleaned}'; expected one of: {supported}."
            )
        return cleaned

    @field_validator("market_data_secondary_provider", mode="before")
    @classmethod
    def _validate_market_data_secondary_provider(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        cleaned = validate_non_blank_text(value, "market_data_secondary_provider").lower()
        if cleaned not in SUPPORTED_MARKET_DATA_PROVIDERS:
            supported = ", ".join(SUPPORTED_MARKET_DATA_PROVIDERS)
            raise DomainValidationError(
                f"Unsupported market_data_secondary_provider '{cleaned}'; "
                f"expected one of: {supported}."
            )
        return cleaned

    @field_validator("market_data_access_token", mode="after")
    @classmethod
    def _validate_access_token(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not value.get_secret_value().strip():
            raise DomainValidationError("market_data_access_token must not be blank.")
        return value

    @field_validator("market_data_stream_backpressure_policy", mode="before")
    @classmethod
    def _validate_stream_backpressure_policy(cls, value: object) -> str:
        cleaned = validate_non_blank_text(value, "market_data_stream_backpressure_policy").upper()
        if cleaned not in SUPPORTED_STREAM_BACKPRESSURE_POLICIES:
            supported = ", ".join(SUPPORTED_STREAM_BACKPRESSURE_POLICIES)
            raise DomainValidationError(
                f"Unsupported market_data_stream_backpressure_policy '{cleaned}'; "
                f"expected one of: {supported}."
            )
        return cleaned

    @model_validator(mode="after")
    def _validate_environment_safety(self) -> AppSettings:
        if self.environment == Environment.PRODUCTION and self.debug:
            raise DomainValidationError(
                "Debug mode cannot be enabled when environment is 'production'."
            )
        if self.market_data_provider == "mock":
            configured_credentials = [
                field_name
                for field_name, secret_val in (
                    ("market_data_api_key", self.market_data_api_key),
                    ("market_data_api_secret", self.market_data_api_secret),
                    ("market_data_access_token", self.market_data_access_token),
                )
                if secret_val is not None
            ]
            if configured_credentials:
                fields = ", ".join(configured_credentials)
                raise DomainValidationError(
                    f"Mock market_data_provider does not accept credentials ({fields})."
                )
        if (
            self.market_data_secondary_provider is not None
            and self.market_data_secondary_provider == self.market_data_provider
        ):
            raise DomainValidationError(
                "market_data_secondary_provider must differ from market_data_provider."
            )
        if (
            self.market_data_connect_timeout_seconds is not None
            and self.market_data_connect_timeout_seconds > self.market_data_timeout_seconds
        ):
            raise DomainValidationError(
                "market_data_connect_timeout_seconds cannot exceed market_data_timeout_seconds."
            )
        if (
            self.market_data_stream_heartbeat_timeout_seconds
            < self.market_data_stream_heartbeat_interval_seconds
        ):
            raise DomainValidationError(
                "market_data_stream_heartbeat_timeout_seconds cannot be less than "
                "market_data_stream_heartbeat_interval_seconds."
            )
        return self

    def safe_display_summary(self) -> dict[str, str | bool]:
        """Return a sanitized dictionary of settings safe for UI health display and logs.

        Explicitly excludes database hosts, ports, usernames, passwords, and connection strings.
        """
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "environment": self.environment.value,
            "debug": self.debug,
            "log_level": self.log_level.value,
        }


def load_settings() -> AppSettings:
    """Load and validate application settings, raising ConfigurationError on failure.

    Suppresses the raw Pydantic `ValidationError` traceback context (`from None`) so that
    raw `input_value` payloads from environment variables are never leaked in stack traces.
    """
    try:
        return AppSettings()
    except ValidationError as exc:
        field_diagnostics: list[str] = []
        for err in exc.errors():
            field_path = ".".join(str(part) for part in err["loc"]) or "settings"
            err_type = str(err.get("type", "validation_error"))
            field_diagnostics.append(f"{field_path} ({err_type})")
        summary = ", ".join(field_diagnostics)
        raise ConfigurationError(
            f"Invalid application configuration for field(s): {summary}."
        ) from None

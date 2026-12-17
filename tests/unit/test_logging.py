"""Unit tests for structured logging configuration and credential redaction."""

from __future__ import annotations

import io
import logging

import pytest

from config.logging_config import (
    OptionsLabStreamHandler,
    StructuredLogFormatter,
    configure_logging,
    get_logger,
    redact_sensitive_text,
)
from core.enums import LogLevel
from core.exceptions import ConfigurationError


def test_configure_logging_prevents_duplicate_handlers() -> None:
    """Verify repeated calls to configure_logging do not attach duplicate handlers."""
    logger = configure_logging(level=LogLevel.INFO, logger_name="optionslab.test_dedup")
    initial_managed = [h for h in logger.handlers if isinstance(h, OptionsLabStreamHandler)]
    assert len(initial_managed) == 1

    # Re-initialize multiple times with different levels
    configure_logging(level=LogLevel.DEBUG, logger_name="optionslab.test_dedup")
    configure_logging(level="WARNING", logger_name="optionslab.test_dedup")

    final_managed = [h for h in logger.handlers if isinstance(h, OptionsLabStreamHandler)]
    assert len(final_managed) == 1
    assert logger.level == logging.WARNING


def test_configure_logging_rejects_invalid_level() -> None:
    """Verify unsupported log level raises ConfigurationError."""
    with pytest.raises(ConfigurationError, match="Unsupported log level"):
        configure_logging(level="INVALID_LEVEL")


def test_get_logger_namespace_resolution() -> None:
    """Verify get_logger returns properly namespaced child loggers."""
    root = get_logger()
    child = get_logger("pricing")
    already_prefixed = get_logger("optionslab.risk")

    assert root.name == "optionslab"
    assert child.name == "optionslab.pricing"
    assert already_prefixed.name == "optionslab.risk"


def test_structured_formatter_redacts_credentials_and_formats_exceptions() -> None:
    """Verify secrets and connection strings are redacted in log messages and tracebacks."""
    stream = io.StringIO()
    handler = OptionsLabStreamHandler(stream=stream)
    handler.setFormatter(StructuredLogFormatter())

    logger = logging.getLogger("optionslab.test_redact")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    logger.info(
        "Connecting to postgresql://admin:MyS3cretPass!@db.internal:5432/optionslab "
        "with api_key=abc123xyz987 and password = topsecretvalue"
    )

    try:
        raise RuntimeError("Failed auth for token: secret_bearer_token_999")
    except RuntimeError:
        logger.exception("Authentication error occurred")

    output = stream.getvalue()
    assert "MyS3cretPass!" not in output
    assert "abc123xyz987" not in output
    assert "topsecretvalue" not in output
    assert "secret_bearer_token_999" not in output
    assert "[REDACTED]" in output
    assert "RuntimeError" in output


def test_structured_logger_redacts_all_audit_f01_credential_patterns() -> None:
    """Verify actual formatted log output redacts prefixed, quoted, JSON, and Bearer secrets."""
    stream = io.StringIO()
    handler = OptionsLabStreamHandler(stream=stream)
    handler.setFormatter(StructuredLogFormatter())

    logger = logging.getLogger("optionslab.test_f01_patterns")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    secrets = [
        "PlainPassSecret01",
        "DbPassSecret02",
        "EnvDbPassSecret03",
        "AccessTokenSecret04",
        "ClientSecretVal05",
        "DoubleQuotedSecret06",
        "SingleQuotedSecret07",
        "JsonPassSecret08",
        "JsonTokenSecret09",
        "BearerJwtSecret10. Payload.Sig",
    ]

    logger.info("Auth attempt: password=%s", secrets[0])
    logger.info("DB config: db_password=%s", secrets[1])
    logger.info("Env dump: OPTIONSLAB_DB_PASSWORD=%s", secrets[2])
    logger.info("OAuth: access_token=%s client_secret=%s", secrets[3], secrets[4])
    logger.info("Quoted kv: password=\"%s\" and passwd='%s'", secrets[5], secrets[6])
    logger.info(
        'JSON payload: {"password": "%s", "access_token": "%s"}',
        secrets[7],
        secrets[8],
    )
    logger.info("Header: Authorization: Bearer %s", "BearerJwtSecret10.Payload.Sig")

    formatted_logs = stream.getvalue()
    for secret in [
        "PlainPassSecret01",
        "DbPassSecret02",
        "EnvDbPassSecret03",
        "AccessTokenSecret04",
        "ClientSecretVal05",
        "DoubleQuotedSecret06",
        "SingleQuotedSecret07",
        "JsonPassSecret08",
        "JsonTokenSecret09",
        "BearerJwtSecret10.Payload.Sig",
    ]:
        assert secret not in formatted_logs, f"Secret '{secret}' leaked in formatted logs!"

    assert 'password="[REDACTED]"' in formatted_logs
    assert '"password": "[REDACTED]"' in formatted_logs
    assert "Authorization: Bearer [REDACTED]" in formatted_logs


def test_redact_sensitive_text_helper() -> None:
    """Verify direct redaction of key-value and URL credentials."""
    raw = "db_url=postgresql://user:p@ssw0rd@localhost:5432/db secret=my_secret"
    redacted = redact_sensitive_text(raw)
    assert "p@ssw0rd" not in redacted
    assert "my_secret" not in redacted
    assert "[REDACTED]" in redacted


def test_redact_sensitive_text_covers_market_data_auth_fields() -> None:
    """Verify provider HTTP headers and auth tokens are redacted while Bearer format holds."""
    secrets = [
        "req_tok_val_111",
        "acc_tok_val_222",
        "feed_tok_val_333",
        "auth_code_val_444",
        "x_api_key_val_555",
        "auth_hdr_raw_666",
        "auth_basic_val_777",
    ]
    sample = (
        f'request_token={secrets[0]} access_token="{secrets[1]}" '
        f"feed_token='{secrets[2]}' auth_code={secrets[3]} "
        f"x-api-key: {secrets[4]} authorization: {secrets[5]} "
        f"Authorization: Basic {secrets[6]} Authorization: Bearer tok_bearer_888"
    )
    redacted = redact_sensitive_text(sample)
    for item in [*secrets, "tok_bearer_888"]:
        assert item not in redacted
    assert "Authorization: Bearer [REDACTED]" in redacted
    assert "Authorization: Basic [REDACTED]" in redacted

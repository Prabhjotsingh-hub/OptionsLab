"""Structured logging configuration with credential redaction and handler deduplication."""

from __future__ import annotations

import logging
import re
import sys
from datetime import UTC, datetime

from core.enums import LogLevel
from core.exceptions import ConfigurationError

ROOT_LOGGER_NAME = "optionslab"

_SENSITIVE_KEY_NAME = (
    r"(?:[a-z0-9_-]*?(?:password|passwd|pwd|secret|token|api_key|api-key|apikey|"
    r"privatekey|private_key|private-key|totp|mpin|connection_string|auth_code|authorization))"
)

_URL_CREDENTIALS_PATTERN = re.compile(r"(?i)([a-z0-9+.-]+://[^:\s/@]+:)([^@\s]+)(@)")
_BEARER_TOKEN_PATTERN = re.compile(r"(?i)\b(bearer\s+)([^\s,;\"'}\]\)]+)")
_AUTH_SCHEME_PATTERN = re.compile(
    r"(?i)(\bauthorization\b\s*[:=]\s*(?!bearer\b)(?:basic|token|digest|enctoken|apikey)\s+)"
    r"([^\s,;\"'}\]\)]+)"
)
_DOUBLE_QUOTED_KV_PATTERN = re.compile(
    rf'(?i)(["\']?\b{_SENSITIVE_KEY_NAME}\b["\']?\s*[:=]\s*)"([^"\r\n]*)"'
)
_SINGLE_QUOTED_KV_PATTERN = re.compile(
    rf"(?i)([\"']?\b{_SENSITIVE_KEY_NAME}\b[\"']?\s*[:=]\s*)'([^'\r\n]*)'"
)
_UNQUOTED_KV_PATTERN = re.compile(
    rf"(?i)([\"']?\b{_SENSITIVE_KEY_NAME}\b[\"']?\s*[:=]\s*)"
    r"(?![\"']|(?:bearer|basic|token|digest|enctoken|apikey)\s+\[REDACTED\])"
    r"([^\s,;\"'}\]\)]+)"
)


def redact_sensitive_text(message: str) -> str:
    """Redact potential credential values from a log message or traceback string.

    Covers:
    - Basic-auth URL credentials (`postgresql://user:secret@host/db`)
    - Authorization headers (`Authorization: Bearer <token>`, Basic/Token/enctoken/raw values)
    - Standalone, hyphenated, and underscore-prefixed sensitive keys (`password`, `db_password`,
      `OPTIONSLAB_DB_PASSWORD`, `access_token`, `request_token`, `feed_token`, `auth_code`,
      `client_secret`, `api_key`, `x-api-key`, `authorization`, etc.)
    - Unquoted, single-quoted, double-quoted, and JSON key-value representations.
    """
    redacted = _URL_CREDENTIALS_PATTERN.sub(r"\1[REDACTED]\3", message)
    redacted = _BEARER_TOKEN_PATTERN.sub(r"\1[REDACTED]", redacted)
    redacted = _AUTH_SCHEME_PATTERN.sub(r"\1[REDACTED]", redacted)
    redacted = _DOUBLE_QUOTED_KV_PATTERN.sub(r'\1"[REDACTED]"', redacted)
    redacted = _SINGLE_QUOTED_KV_PATTERN.sub(r"\1'[REDACTED]'", redacted)
    return _UNQUOTED_KV_PATTERN.sub(r"\1[REDACTED]", redacted)


class StructuredLogFormatter(logging.Formatter):
    """Formats log records with UTC ISO-8601 timestamps, logger names, and secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = (
            datetime.fromtimestamp(record.created, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
            + "Z"
        )
        raw_message = record.getMessage()
        safe_message = redact_sensitive_text(raw_message)
        formatted = f"{timestamp} | {record.levelname:<8} | {record.name} | {safe_message}"

        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            formatted = f"{formatted}\n{redact_sensitive_text(exc_text)}"
        elif record.stack_info:
            stack_text = self.formatStack(record.stack_info)
            formatted = f"{formatted}\n{redact_sensitive_text(stack_text)}"
        return formatted


class OptionsLabStreamHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Dedicated stream handler marker class used to prevent duplicate handler attachment."""


def _resolve_log_level(level: LogLevel | str) -> int:
    """Convert a LogLevel enum or level name string into a stdlib logging integer constant."""
    normalized = level.value if isinstance(level, LogLevel) else str(level).strip().upper()
    try:
        enum_level = LogLevel(normalized)
    except ValueError as exc:
        raise ConfigurationError(f"Unsupported log level '{level}'.") from exc
    return int(getattr(logging, enum_level.value))


def configure_logging(
    level: LogLevel | str = LogLevel.INFO,
    logger_name: str = ROOT_LOGGER_NAME,
) -> logging.Logger:
    """Configure and return the application root logger without adding duplicate handlers."""
    numeric_level = _resolve_log_level(level)
    logger = logging.getLogger(logger_name)
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = StructuredLogFormatter()
    managed_handlers = [h for h in logger.handlers if isinstance(h, OptionsLabStreamHandler)]

    if managed_handlers:
        primary_handler = managed_handlers[0]
        primary_handler.setLevel(numeric_level)
        primary_handler.setFormatter(formatter)
        for duplicate in managed_handlers[1:]:
            logger.removeHandler(duplicate)
    else:
        handler = OptionsLabStreamHandler(stream=sys.stderr)
        handler.setLevel(numeric_level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Retrieve a namespaced logger under the OptionsLab hierarchy."""
    if not name or name == ROOT_LOGGER_NAME:
        return logging.getLogger(ROOT_LOGGER_NAME)
    if name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")

"""Thread-safe authentication abstractions for external market-data providers."""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from pydantic import SecretStr

from core.exceptions import DomainValidationError, ProviderAuthenticationError
from core.validators import validate_non_blank_text


def _validate_header_token_component(raw_value: object, field_name: str) -> str:
    cleaned = validate_non_blank_text(raw_value, field_name)
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise DomainValidationError(f"{field_name} contains illegal control characters.")
    return cleaned


_RFC9110_HEADER_NAME_PATTERN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def validate_http_header_name(raw_value: object, field_name: str) -> str:
    """Validate an HTTP header field name against the RFC 9110 token character set."""
    cleaned = _validate_header_token_component(raw_value, field_name)
    if not _RFC9110_HEADER_NAME_PATTERN.fullmatch(cleaned):
        raise DomainValidationError(
            f"{field_name} must be a valid RFC 9110 HTTP header token name."
        )
    return cleaned


def _coerce_secret_token(raw_token: SecretStr | str | None, field_name: str) -> SecretStr | None:
    if raw_token is None:
        return None
    if isinstance(raw_token, SecretStr):
        secret_val = _validate_header_token_component(raw_token.get_secret_value(), field_name)
        return SecretStr(secret_val)
    if isinstance(raw_token, str):
        secret_val = _validate_header_token_component(raw_token, field_name)
        return SecretStr(secret_val)
    raise DomainValidationError(
        f"{field_name} must be a SecretStr, str, or None, not {type(raw_token).__name__}."
    )


@runtime_checkable
class AccessTokenProvider(Protocol):
    """Thread-safe contract supplying authorization headers without leaking credentials."""

    def get_authorization_headers(self) -> Mapping[str, str]:
        """Return HTTP authorization headers or raise ProviderAuthenticationError if unavailable."""
        ...

    def invalidate_token(self) -> None:
        """Explicitly invalidate any currently held session token."""
        ...


class BearerAccessTokenProvider:
    """Thread-safe bearer/token provider holding an explicit SecretStr daily access token."""

    def __init__(
        self,
        access_token: SecretStr | str | None = None,
        *,
        header_name: str = "Authorization",
        scheme: str | None = "Bearer",
    ) -> None:
        clean_header = validate_http_header_name(header_name, "header_name")
        clean_scheme = (
            _validate_header_token_component(scheme, "scheme") if scheme is not None else None
        )
        self._header_name = clean_header
        self._scheme = clean_scheme
        self._lock = threading.Lock()
        self._token: SecretStr | None = _coerce_secret_token(access_token, "access_token")

    @property
    def has_token(self) -> bool:
        """Return True when a non-empty access token is currently held."""
        with self._lock:
            return self._token is not None

    def get_authorization_headers(self) -> MappingProxyType[str, str]:
        """Return read-only HTTP authorization headers for the current token."""
        with self._lock:
            token = self._token
        if token is None:
            raise ProviderAuthenticationError(
                "Access token is missing or invalidated; explicit re-authentication is required."
            )
        raw_secret = token.get_secret_value()
        header_value = f"{self._scheme} {raw_secret}" if self._scheme else raw_secret
        return MappingProxyType({self._header_name: header_value})

    def replace_token(self, new_token: SecretStr | str) -> None:
        """Validate and atomically replace the held access token."""
        coerced = _coerce_secret_token(new_token, "access_token")
        if coerced is None:
            raise DomainValidationError("new_token must not be None.")
        with self._lock:
            self._token = coerced

    def invalidate_token(self) -> None:
        """Clear the held access token so subsequent calls require explicit replacement."""
        with self._lock:
            self._token = None

    def __repr__(self) -> str:
        return (
            f"BearerAccessTokenProvider(header_name={self._header_name!r}, "
            f"scheme={self._scheme!r}, has_token={self.has_token})"
        )

    def __str__(self) -> str:
        return self.__repr__()

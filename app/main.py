"""Minimal Streamlit entry point for OptionsLab (Phase 1 — Engineering Foundation).

Run with:
    python -m streamlit run app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is importable when executed via `python -m streamlit run app/main.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st  # noqa: E402

from config.logging_config import configure_logging, get_logger  # noqa: E402
from config.settings import AppSettings, load_settings  # noqa: E402
from core.exceptions import ConfigurationError  # noqa: E402


def build_health_report(settings: AppSettings) -> dict[str, str | bool]:
    """Build a sanitized runtime health report suitable for UI presentation."""
    summary = settings.safe_display_summary()
    return {
        "status": "OPERATIONAL",
        "phase": "Phase 1 — Engineering Foundation",
        "app_name": str(summary["app_name"]),
        "app_version": str(summary["app_version"]),
        "environment": str(summary["environment"]),
        "debug": bool(summary["debug"]),
        "log_level": str(summary["log_level"]),
    }


def initialize_application(
    settings_override: AppSettings | None = None,
) -> tuple[AppSettings, dict[str, str | bool]]:
    """Initialize application settings, structured logging, and health status."""
    settings = settings_override if settings_override is not None else load_settings()
    configure_logging(level=settings.log_level)
    logger = get_logger("app.main")
    logger.info(
        "Initialized %s v%s in '%s' environment.",
        settings.app_name,
        settings.app_version,
        settings.environment.value,
    )
    return settings, build_health_report(settings)


def render_app(settings_override: AppSettings | None = None) -> None:
    """Render the minimal Phase 1 Streamlit foundation health view."""
    st.set_page_config(
        page_title="OptionsLab — System Health",
        layout="centered",
    )

    try:
        settings, health = initialize_application(settings_override=settings_override)
    except ConfigurationError as exc:
        logger = configure_logging()
        logger.error("Application startup aborted due to invalid configuration: %s", exc)
        st.error(
            f"Startup Configuration Error: Application settings failed validation. Details: {exc}"
        )
        return

    st.title(f"{settings.app_name}")
    st.caption(f"Advanced Options Analytics & Risk Intelligence Platform — v{settings.app_version}")

    st.subheader("System Health & Runtime Status")
    col_status, col_version, col_env = st.columns(3)
    col_status.metric(label="Health Status", value=str(health["status"]))
    col_version.metric(label="Version", value=str(health["app_version"]))
    col_env.metric(label="Environment", value=str(health["environment"]).upper())

    st.subheader("Sanitized Runtime Configuration")
    st.table(
        [
            {"Property": "Application Name", "Value": str(health["app_name"])},
            {"Property": "Application Version", "Value": str(health["app_version"])},
            {"Property": "Active Phase", "Value": str(health["phase"])},
            {"Property": "Environment", "Value": str(health["environment"])},
            {"Property": "Debug Mode", "Value": str(health["debug"])},
            {"Property": "Log Level", "Value": str(health["log_level"])},
        ]
    )

    st.info(
        "Phase 1 Engineering Foundation is active. Quantitative pricing, payoff computation, "
        "option Greeks, volatility analytics, and market data ingestion are deferred to "
        "subsequent authorized phases."
    )


if __name__ == "__main__":
    render_app()

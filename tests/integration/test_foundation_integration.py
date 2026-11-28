"""Integration tests verifying layer boundaries, configuration, and Streamlit startup."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.main import build_health_report, initialize_application
from config.settings import AppSettings
from core.enums import Environment, LogLevel
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.models.strategy import Strategy, StrategyLeg


def test_domain_layer_has_zero_forbidden_dependencies() -> None:
    """Verify that no module in core/ imports streamlit, sqlalchemy, psycopg, or config."""
    core_dir = Path(__file__).resolve().parent.parent.parent / "core"
    forbidden_roots = {"streamlit", "sqlalchemy", "psycopg", "config", "app"}

    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    assert root_pkg not in forbidden_roots, (
                        f"Domain module {py_file.name} imports forbidden package '{root_pkg}'."
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_pkg = node.module.split(".")[0]
                assert root_pkg not in forbidden_roots, (
                    f"Domain module {py_file.name} imports from forbidden package '{root_pkg}'."
                )


def test_application_initialization_and_health_report() -> None:
    """Verify application initialization wires settings, logging, and health status cleanly."""
    custom_settings = AppSettings(
        _env_file=None,
        app_name="OptionsLab",
        app_version="0.1.0",
        environment=Environment.TESTING,
        debug=False,
        log_level=LogLevel.INFO,
    )
    settings, health = initialize_application(settings_override=custom_settings)
    assert settings == custom_settings
    assert health == build_health_report(custom_settings)
    assert health["status"] == "OPERATIONAL"
    assert health["environment"] == "testing"
    assert "db_password" not in health


def test_domain_models_usable_independently_of_ui(
    sample_asset: UnderlyingAsset,
    sample_call_contract: OptionContract,
    sample_long_leg: StrategyLeg,
    sample_utc_timestamp: object,
) -> None:
    """Verify domain models compose and serialize without starting any UI session."""
    assert sample_call_contract.underlying_asset_id == sample_asset.asset_id
    strategy = Strategy(
        strategy_id="strat-int-001",
        name="Single Call Strategy",
        legs=(sample_long_leg,),
        created_at=sample_utc_timestamp,  # type: ignore[arg-type]
    )
    dumped = strategy.model_dump(mode="json")
    restored = Strategy.model_validate(dumped)
    assert restored == strategy


def test_streamlit_app_smoke_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute app/main.py using Streamlit's AppTest harness to verify headless rendering."""
    monkeypatch.setenv("OPTIONSLAB_ENVIRONMENT", "testing")
    monkeypatch.setenv("OPTIONSLAB_LOG_LEVEL", "INFO")
    monkeypatch.setenv("OPTIONSLAB_DB_PASSWORD", "never_display_this_secret_in_ui")

    app_path = Path(__file__).resolve().parent.parent.parent / "app" / "main.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert at.title[0].value == "OptionsLab"
    assert any(m.value == "OPERATIONAL" for m in at.metric)

    # Verify secret password is never rendered anywhere in the UI
    full_rendered_text = " ".join(
        [t.value for t in at.title]
        + [c.value for c in at.caption]
        + [i.value for i in at.info]
        + [m.value for m in at.metric]
    )
    assert "never_display_this_secret_in_ui" not in full_rendered_text


def test_streamlit_app_handles_configuration_error_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid configuration displays a clean startup error without crashing."""
    monkeypatch.setenv("OPTIONSLAB_ENVIRONMENT", "invalid_env_name")

    app_path = Path(__file__).resolve().parent.parent.parent / "app" / "main.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.error) == 1
    assert "Startup Configuration Error" in at.error[0].value

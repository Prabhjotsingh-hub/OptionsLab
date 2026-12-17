"""Unit tests for Stage 7.2 protocols, package exports, and architectural boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

import market_data
from core.models.asset import UnderlyingAsset
from market_data.cache import InMemoryMarketDataCache
from market_data.protocols import MarketDataCache, MarketDataProvider
from market_data.providers.mock import MockMarketDataProvider


class _IncompleteProvider:
    @property
    def provider_id(self) -> str:
        return "incomplete"


def test_protocol_conformance_and_non_conformance() -> None:
    provider = MockMarketDataProvider()
    cache: InMemoryMarketDataCache[UnderlyingAsset] = InMemoryMarketDataCache()

    assert isinstance(provider, MarketDataProvider)
    assert isinstance(cache, MarketDataCache)
    assert not isinstance(_IncompleteProvider(), MarketDataProvider)
    assert not isinstance({}, MarketDataCache)


def test_market_data_exports_and_architecture_boundaries() -> None:
    assert len(market_data.__all__) == len(set(market_data.__all__))

    repo_root = Path(__file__).resolve().parent.parent.parent
    md_dir = repo_root / "market_data"
    core_dir = repo_root / "core"

    forbidden_in_all_md = {
        "requests",
        "aiohttp",
        "urllib3",
        "sqlalchemy",
        "psycopg",
        "streamlit",
    }
    httpx_allowed_relpaths = {Path("providers/base_http.py")}
    for py_file in md_dir.rglob("*.py"):
        rel = py_file.relative_to(md_dir)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_in_all_md
                    if rel not in httpx_allowed_relpaths:
                        assert root != "httpx"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_in_all_md
                if rel not in httpx_allowed_relpaths:
                    assert root != "httpx"

    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in {"market_data", "httpx"}
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in {"market_data", "httpx"}

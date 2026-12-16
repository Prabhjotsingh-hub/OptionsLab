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

    forbidden_in_md = {
        "httpx",
        "requests",
        "aiohttp",
        "urllib3",
        "sqlalchemy",
        "psycopg",
        "streamlit",
    }
    for py_file in md_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_in_md
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_in_md

    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "market_data"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "market_data"

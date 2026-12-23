"""Unit tests for Phase 11.3 regime diagnostics, walk-forward, and boundary isolation."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from backtesting.validation.enums import EmbargoMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from core.enums import BarInterval
from market_data.historical.enums import DataOrigin
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import HistoricalDataProvenance, HistoricalPriceBar
from market_data.historical.sqlite_store import SQLiteHistoricalStore
from market_data.instruments import InstrumentKind, InstrumentStatus
from ml.features.models import FeatureVector
from ml.regimes import (
    DEFAULT_REGIME_FEATURE_IDS,
    CanonicalRegimeLabel,
    GMMRegimeConfig,
    HMMRegimeConfig,
    RegimeCausalityError,
    compute_regime_diagnostics,
    compute_regime_distribution_shift,
    fit_preprocessing_artifact,
    generate_causal_regime_feature_vectors,
    run_purged_walk_forward_regime_evaluation,
)

_ROOT = Path(__file__).resolve().parents[2]
_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _seed_regime_store(n_trading_days: int = 230) -> tuple[SQLiteHistoricalStore, list[datetime]]:
    store = SQLiteHistoricalStore(":memory:")
    ver = HistoricalInstrumentVersion(
        canonical_instrument_id=_NIFTY_ID,
        underlying_id="NIFTY50",
        exchange="NSE",
        segment="NSE_INDEX",
        instrument_kind=InstrumentKind.INDEX,
        trading_symbol="NIFTY 50",
        currency="INR",
        status=InstrumentStatus.ACTIVE,
        effective_from_utc=datetime(2020, 1, 1, 0, 0, tzinfo=UTC),
        available_at_utc=datetime(2020, 1, 1, 0, 0, tzinfo=UTC),
        source_provider="SYNTHETIC",
    )
    store.save_instrument_versions([ver])
    prov = HistoricalDataProvenance(
        source="SYNTHETIC_REGIME_TEST",
        data_origin=DataOrigin.SYNTHETIC,
        dataset_id="ds_wf_synth",
        is_adjusted=False,
    )

    days: list[date] = []
    cur = date(2024, 1, 2)
    while len(days) < n_trading_days:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    bars: list[HistoricalPriceBar] = []
    price = 20000.0
    for idx, d in enumerate(days):
        # Smooth low-vol periods vs turbulent volatile periods
        if 90 <= idx < 130 or idx >= 195:
            step_ret = 0.022 if idx % 2 == 0 else -0.024
        else:
            step_ret = 0.0025 if idx % 3 != 0 else -0.001
        price = max(1000.0, price * (1.0 + step_ret))
        c = Decimal(f"{price:.2f}")
        obs_ts = datetime(d.year, d.month, d.day, 10, 0, tzinfo=UTC)
        bars.append(
            HistoricalPriceBar(
                canonical_instrument_id=_NIFTY_ID,
                interval=BarInterval.ONE_DAY,
                observation_timestamp_utc=obs_ts,
                available_at_utc=obs_ts + timedelta(hours=2),
                open=c - Decimal("15"),
                high=c + Decimal("60"),
                low=c - Decimal("55"),
                close=c,
                volume=Decimal(500_000 + (idx % 10) * 15_000),
                currency="INR",
                provenance=prov,
            )
        )
    store.save_price_bars(bars)
    decision_times = [b.available_at_utc + timedelta(minutes=30) for b in bars]
    return store, decision_times


class TestRegimeDiagnosticsWalkForwardAndPurity:
    def test_purged_walk_forward_regime_evaluation_isolates_folds_and_holdout(self) -> None:
        store, decision_times = _seed_regime_store(230)
        vectors: tuple[FeatureVector, ...] = generate_causal_regime_feature_vectors(
            store,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=decision_times,
        )
        valid_vecs = [v for v in vectors if v.is_complete_valid]
        assert len(valid_vecs) >= 140

        holdout_cutoff = valid_vecs[-15].prediction_timestamp_utc
        train_sec = int(
            (
                valid_vecs[75].prediction_timestamp_utc - valid_vecs[0].prediction_timestamp_utc
            ).total_seconds()
        )
        test_sec = int(timedelta(days=30).total_seconds())
        step_sec = int(timedelta(days=30).total_seconds())

        wf_cfg = WalkForwardConfig(
            validation_id="wf_regime_eval",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=train_sec,
            test_window_seconds=test_sec,
            step_seconds=step_sec,
            pre_eval_purge_gap_seconds=int(timedelta(days=2).total_seconds()),
            embargo=EmbargoConfig(
                mode=EmbargoMode.FIXED_DURATION,
                embargo_duration_seconds=int(timedelta(days=2).total_seconds()),
            ),
            holdout_start_utc=holdout_cutoff,
            max_folds=4,
        )

        evals = run_purged_walk_forward_regime_evaluation(
            valid_vecs,
            walk_forward_config=wf_cfg,
            r2_config=GMMRegimeConfig(
                n_components=2,
                min_component_occupancy_ratio=0.05,
                min_samples_required=20,
                n_init=3,
            ),
            r3_config=HMMRegimeConfig(
                n_states=2,
                min_state_occupancy_ratio=0.05,
                min_samples_required=25,
                n_init=3,
            ),
        )
        assert len(evals) >= 1
        for ev in evals:
            assert ev.r2_artifact.metadata.training_end_utc <= ev.train_end_utc
            assert ev.r3_artifact.metadata.training_end_utc <= ev.train_end_utc
            assert ev.test_end_utc <= holdout_cutoff
            assert ev.r3_test_series.results[0].provenance.is_out_of_sample is True
            assert "total_variation_distance" in ev.r3_train_vs_test_shift

    def test_preprocessing_rejects_future_availability_leakage_and_diagnostics_shift(self) -> None:
        from tests.unit.test_ml_regime_gmm import _synthetic_3_cluster_vectors

        vecs = _synthetic_3_cluster_vectors(n_per_cluster=20, seed=10)
        # Try fitting preprocessing declaring an earlier training_end_utc than the samples
        with pytest.raises(RegimeCausalityError, match="outside declared"):
            fit_preprocessing_artifact(
                vecs,
                feature_ids=("vol_realized_ann_20p", "trend_ewma_ratio_12_26"),
                training_end_utc=vecs[10].prediction_timestamp_utc,
            )

        # Distribution shift & rare-regime collapse detection check
        from ml.regimes import RuleBasedHysteresisClassifier
        from tests.unit.test_ml_regime_rules import _make_rule_vector

        clf = RuleBasedHysteresisClassifier()
        calm_vecs = [_make_rule_vector(i, vol20=0.10, ratio=1.0) for i in range(10)]
        stress_vecs = [_make_rule_vector(i, vol20=0.30, ratio=1.6) for i in range(10)]
        s1 = clf.infer_series(calm_vecs)
        s2 = clf.infer_series(stress_vecs)
        assert s1.diagnostics.collapse_detected is True  # NORMAL & STRESS empty (<5%)
        shift = compute_regime_distribution_shift(s1.diagnostics, s2.diagnostics)
        assert shift["total_variation_distance"] == pytest.approx(1.0, abs=1e-12)

        diag_check = compute_regime_diagnostics(
            s1.results,
            canonical_labels=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
            ),
        )
        assert diag_check.regime_counts[CanonicalRegimeLabel.LOW_VOLATILITY] == 10

    def test_phase113_package_purity_and_no_forbidden_imports(self) -> None:
        # Zero datetime.now() and zero scipy/sklearn/pandas inside ml/regimes
        regimes_dir = _ROOT / "ml" / "regimes"
        forbidden = {"pandas", "scipy", "sklearn"}
        for py_path in sorted(regimes_dir.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden, (
                            f"Forbidden import {alias.name} in {py_path}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden, (
                        f"Forbidden import {node.module} in {py_path}"
                    )
                elif (
                    isinstance(node, ast.Attribute)
                    and node.attr == "now"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "datetime"
                ):
                    raise AssertionError(f"datetime.now() forbidden in {py_path}")

        assert len(DEFAULT_REGIME_FEATURE_IDS) == 5

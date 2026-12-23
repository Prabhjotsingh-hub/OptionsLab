"""Unit tests for R1 Rule-Based Hysteresis Regime Classifier."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ml.features.enums import FeatureObservationStatus, FeatureUnit
from ml.features.models import FeatureObservation, FeatureProvenance, FeatureVector
from ml.regimes import (
    CanonicalRegimeLabel,
    RegimeCausalityError,
    RegimeInferenceStatus,
    RegimeTrendDescriptor,
    RuleBasedHysteresisClassifier,
    RuleHysteresisConfig,
)


def _make_rule_vector(
    step_idx: int,
    *,
    vol20: float | None,
    ratio: float | None,
    trend: float | None = 0.0,
    vol_status: FeatureObservationStatus = FeatureObservationStatus.VALID,
    ratio_status: FeatureObservationStatus = FeatureObservationStatus.VALID,
    avail_delay_hours: int = 2,
) -> FeatureVector:
    base = datetime(2025, 1, 2, 10, 0, tzinfo=UTC) + timedelta(days=step_idx)
    pred_ts = base + timedelta(hours=3)
    avail_ts = base + timedelta(hours=avail_delay_hours)
    prov = FeatureProvenance(
        source_dataset_ids=("synth",),
        source_names=("SYNTHETIC",),
        source_record_count=1,
        earliest_observation_utc=base,
        latest_observation_utc=base,
        max_available_at_utc=avail_ts,
        is_synthetic_source=True,
        input_checksum_sha256="d" * 64,
    )
    obs_vol = FeatureObservation(
        feature_id="vol_realized_ann_20p",
        version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        observation_timestamp_utc=base,
        available_at_utc=avail_ts if avail_delay_hours <= 3 else pred_ts,
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        value=vol20 if vol_status == FeatureObservationStatus.VALID else None,
        unit=FeatureUnit.ANNUALIZED_VOLATILITY,
        status=vol_status,
        provenance=prov,
    )
    obs_ratio = FeatureObservation(
        feature_id="vol_ratio_5p_20p",
        version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        observation_timestamp_utc=base,
        available_at_utc=avail_ts if avail_delay_hours <= 3 else pred_ts,
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        value=ratio if ratio_status == FeatureObservationStatus.VALID else None,
        unit=FeatureUnit.VOLATILITY_RATIO,
        status=ratio_status,
        provenance=prov,
    )
    obs_trend = FeatureObservation(
        feature_id="trend_ewma_ratio_12_26",
        version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        observation_timestamp_utc=base,
        available_at_utc=avail_ts if avail_delay_hours <= 3 else pred_ts,
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        value=trend,
        unit=FeatureUnit.PRICE_RATIO,
        status=FeatureObservationStatus.VALID,
        provenance=prov,
    )
    return FeatureVector(
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        observations=(obs_vol, obs_ratio, obs_trend),
    )


class TestRuleBasedHysteresisClassifier:
    def test_entry_exit_hysteresis_prevents_boundary_whipsaw(self) -> None:
        cfg = RuleHysteresisConfig(
            low_vol_enter_threshold=0.12,
            low_vol_exit_threshold=0.145,
            stress_vol_enter_threshold=0.22,
            stress_vol_exit_threshold=0.19,
            stress_ratio_enter_threshold=1.45,
            stress_ratio_exit_threshold=1.25,
            low_enter_confirm_bars=2,
            low_exit_confirm_bars=2,
            stress_enter_confirm_bars=1,
            stress_exit_confirm_bars=2,
            initialize_from_first_valid=True,
        )
        clf = RuleBasedHysteresisClassifier(cfg)

        # Day 0: low vol 0.10 -> initializes directly into LOW_VOLATILITY
        # Day 1..3: oscillates 0.13 -> 0.14 -> 0.135 inside hysteresis band (< 0.145) -> stays LOW
        # Day 4..5: exceeds low_vol_exit (0.15) for 2 bars -> transitions to NORMAL_VOLATILITY
        # Day 6: ratio shock 1.50 triggers immediate stress escalation
        # Day 7: vol drops to 0.18, ratio drops to 1.10 (1 bar) -> held in STRESS (1/2)
        # Day 8: vol 0.18, ratio 1.10 (2nd consecutive clear bar) -> de-escalates to NORMAL
        vecs = [
            _make_rule_vector(0, vol20=0.10, ratio=1.00, trend=0.02),
            _make_rule_vector(1, vol20=0.13, ratio=1.05, trend=0.005),
            _make_rule_vector(2, vol20=0.14, ratio=1.05, trend=0.00),
            _make_rule_vector(3, vol20=0.135, ratio=1.02, trend=-0.02),
            _make_rule_vector(4, vol20=0.15, ratio=1.10, trend=-0.02),
            _make_rule_vector(5, vol20=0.155, ratio=1.10, trend=-0.02),
            _make_rule_vector(6, vol20=0.18, ratio=1.50, trend=-0.03),
            _make_rule_vector(7, vol20=0.18, ratio=1.10, trend=0.0),
            _make_rule_vector(8, vol20=0.18, ratio=1.10, trend=0.02),
        ]
        series = clf.infer_series(vecs)
        labels = [r.canonical_label for r in series.results]
        assert labels == [
            CanonicalRegimeLabel.LOW_VOLATILITY,
            CanonicalRegimeLabel.LOW_VOLATILITY,
            CanonicalRegimeLabel.LOW_VOLATILITY,
            CanonicalRegimeLabel.LOW_VOLATILITY,
            CanonicalRegimeLabel.LOW_VOLATILITY,  # 1/2 exit confirm
            CanonicalRegimeLabel.NORMAL_VOLATILITY,  # transitioned on bar 2
            CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,  # ratio shock immediate
            CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,  # 1/2 stress exit confirm
            CanonicalRegimeLabel.NORMAL_VOLATILITY,  # de-escalated on bar 2
        ]
        assert series.results[0].trend_descriptor == RegimeTrendDescriptor.UPTREND
        assert series.results[6].trend_descriptor == RegimeTrendDescriptor.DOWNTREND
        assert series.results[4].is_uncertain is True
        assert len(series.transitions) == 3

        # Deterministic replay yields bit-exact checksum
        series_repeat = clf.infer_series(vecs)
        assert series.series_checksum_sha256 == series_repeat.series_checksum_sha256

    def test_abstain_warmup_and_missing_preserves_state_without_corrupting_dwell(self) -> None:
        clf = RuleBasedHysteresisClassifier()
        vecs = [
            _make_rule_vector(
                0,
                vol20=None,
                ratio=None,
                vol_status=FeatureObservationStatus.WARMUP_INCOMPLETE,
                ratio_status=FeatureObservationStatus.WARMUP_INCOMPLETE,
            ),
            _make_rule_vector(1, vol20=0.10, ratio=1.00),
            _make_rule_vector(
                2, vol20=None, ratio=1.00, vol_status=FeatureObservationStatus.MISSING_DATA
            ),
            _make_rule_vector(3, vol20=0.11, ratio=1.00),
        ]
        series = clf.infer_series(vecs)
        assert series.results[0].status == RegimeInferenceStatus.ABSTAINED_WARMUP
        assert series.results[1].status == RegimeInferenceStatus.VALID
        assert series.results[1].canonical_label == CanonicalRegimeLabel.LOW_VOLATILITY
        assert series.results[2].status == RegimeInferenceStatus.ABSTAINED_MISSING_DATA
        assert series.results[3].canonical_label == CanonicalRegimeLabel.LOW_VOLATILITY
        assert series.results[3].dwell_bars == 2

    def test_causality_rejection_on_inference_timestamp(self) -> None:
        clf = RuleBasedHysteresisClassifier()
        vec = _make_rule_vector(0, vol20=0.15, ratio=1.0)
        too_early = vec.prediction_timestamp_utc - timedelta(minutes=1)
        with pytest.raises(RegimeCausalityError, match="cannot precede"):
            clf.infer_step(vec, inference_timestamp_utc=too_early)

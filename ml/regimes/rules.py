"""R1: Deterministic Rule-Based Hysteresis Regime Classifier baseline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from market_data.historical.enums import DataOrigin
from ml.features.enums import FeatureObservationStatus
from ml.features.models import FeatureVector, validate_finite_float
from ml.regimes.diagnostics import compute_regime_diagnostics
from ml.regimes.enums import (
    CanonicalRegimeLabel,
    RegimeInferenceStatus,
    RegimeModelFamily,
    RegimeSeriesStatus,
    RegimeTrendDescriptor,
)
from ml.regimes.exceptions import RegimeCausalityError, RegimeValidationError
from ml.regimes.features import extract_feature_vector_availability_utc
from ml.regimes.models import (
    RegimeInferenceResult,
    RegimeInferenceSeries,
    RegimeProbabilityVector,
    RegimeProvenance,
    RegimeTransitionEvent,
    RuleHysteresisConfig,
    canonical_labels_for_k,
    compute_series_checksum,
)
from ml.regimes.provenance import compute_regime_sha256

__all__ = [
    "RuleBasedHysteresisClassifier",
    "RuleHysteresisState",
]

_RULE_CANON_LABELS = canonical_labels_for_k(3)
_LABEL_TO_INDEX: dict[CanonicalRegimeLabel, int] = {
    lbl: idx for idx, lbl in enumerate(_RULE_CANON_LABELS)
}
_RAW_STATE_NAMES: dict[CanonicalRegimeLabel, str] = {
    CanonicalRegimeLabel.LOW_VOLATILITY: "RULE_LOW_VOL",
    CanonicalRegimeLabel.NORMAL_VOLATILITY: "RULE_NORMAL_VOL",
    CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS: "RULE_HIGH_VOL_STRESS",
}


@dataclass(frozen=True, slots=True)
class RuleHysteresisState:
    """Explicit immutable state carried across causal R1 inference steps."""

    active_regime: CanonicalRegimeLabel
    pending_target: CanonicalRegimeLabel | None
    pending_count: int
    dwell_bars: int
    initialized: bool = False


class RuleBasedHysteresisClassifier:
    """Transparent deterministic baseline classifier with hysteresis confirmation bands."""

    def __init__(self, config: RuleHysteresisConfig | None = None) -> None:
        self._config = config or RuleHysteresisConfig()
        self._artifact_id = (
            "r1_rule_" + compute_regime_sha256(self._config.model_dump(mode="json"))[:16]
        )

    @property
    def config(self) -> RuleHysteresisConfig:
        """Return immutable R1 rule configuration."""
        return self._config

    @property
    def artifact_id(self) -> str:
        """Return deterministic SHA-256 derived R1 configuration artifact identifier."""
        return self._artifact_id

    def initial_state(self) -> RuleHysteresisState:
        """Return initial state before first valid observation."""
        return RuleHysteresisState(
            active_regime=self._config.initial_regime,
            pending_target=None,
            pending_count=0,
            dwell_bars=0,
            initialized=False,
        )

    def _classify_trend(self, feature_vector: FeatureVector) -> RegimeTrendDescriptor:
        if self._config.trend_feature_id is None:
            return RegimeTrendDescriptor.UNAVAILABLE
        try:
            obs = feature_vector.get(self._config.trend_feature_id)
        except Exception:
            return RegimeTrendDescriptor.UNAVAILABLE
        if obs.status != FeatureObservationStatus.VALID or obs.value is None:
            return RegimeTrendDescriptor.UNAVAILABLE
        val = validate_finite_float(obs.value, self._config.trend_feature_id)
        if val > self._config.trend_neutral_band:
            return RegimeTrendDescriptor.UPTREND
        if val < -self._config.trend_neutral_band:
            return RegimeTrendDescriptor.DOWNTREND
        return RegimeTrendDescriptor.RANGE_BOUND

    def _evaluate_candidate_target(
        self,
        current: CanonicalRegimeLabel,
        vol_val: float,
        ratio_val: float,
        *,
        initialized: bool,
    ) -> tuple[CanonicalRegimeLabel, int, str | None]:
        """Return `(candidate_regime, required_confirm_bars, reason)` under strict precedence."""
        cfg = self._config
        stress_enter = (
            vol_val > cfg.stress_vol_enter_threshold or ratio_val > cfg.stress_ratio_enter_threshold
        )
        stress_exit_clear = (
            vol_val <= cfg.stress_vol_exit_threshold
            and ratio_val <= cfg.stress_ratio_exit_threshold
        )
        low_enter = (
            vol_val <= cfg.low_vol_enter_threshold and ratio_val <= cfg.stress_ratio_exit_threshold
        )
        low_exit = (
            vol_val > cfg.low_vol_exit_threshold or ratio_val > cfg.stress_ratio_exit_threshold
        )

        # First valid observation initialization policy
        if not initialized and cfg.initialize_from_first_valid:
            if stress_enter:
                return (CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS, 1, None)
            if low_enter:
                return (CanonicalRegimeLabel.LOW_VOLATILITY, 1, None)
            return (CanonicalRegimeLabel.NORMAL_VOLATILITY, 1, None)

        # Precedence: HIGH_VOLATILITY_STRESS strictly dominates other transitions
        if current != CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS and stress_enter:
            return (
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
                cfg.stress_enter_confirm_bars,
                None,
            )

        if current == CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS:
            if stress_exit_clear:
                if low_enter and cfg.low_enter_confirm_bars == 1:
                    return (CanonicalRegimeLabel.LOW_VOLATILITY, cfg.stress_exit_confirm_bars, None)
                return (CanonicalRegimeLabel.NORMAL_VOLATILITY, cfg.stress_exit_confirm_bars, None)
            return (
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
                1,
                "Held HIGH_VOLATILITY_STRESS inside hysteresis band.",
            )

        if current == CanonicalRegimeLabel.LOW_VOLATILITY:
            if low_exit:
                return (CanonicalRegimeLabel.NORMAL_VOLATILITY, cfg.low_exit_confirm_bars, None)
            return (
                CanonicalRegimeLabel.LOW_VOLATILITY,
                1,
                "Held LOW_VOLATILITY inside hysteresis band.",
            )

        # Default remaining regime NORMAL_VOLATILITY checks low-vol entry condition
        if low_enter:
            return (CanonicalRegimeLabel.LOW_VOLATILITY, cfg.low_enter_confirm_bars, None)
        return (CanonicalRegimeLabel.NORMAL_VOLATILITY, 1, None)

    def infer_step(
        self,
        feature_vector: FeatureVector,
        *,
        prior_state: RuleHysteresisState | None = None,
        inference_timestamp_utc: datetime | None = None,
        is_burn_in: bool = False,
    ) -> tuple[RegimeInferenceResult, RuleHysteresisState]:
        """Execute one causal R1 rule inference step without mutating classifier state."""
        state = prior_state if prior_state is not None else self.initial_state()
        inf_ts = inference_timestamp_utc or feature_vector.prediction_timestamp_utc
        if inf_ts < feature_vector.prediction_timestamp_utc:
            raise RegimeCausalityError(
                "inference_timestamp_utc cannot precede feature_vector.prediction_timestamp_utc."
            )

        required_fids = [self._config.vol_feature_id, self._config.vol_ratio_feature_id]
        if self._config.trend_feature_id is not None:
            required_fids.append(self._config.trend_feature_id)

        fvers: dict[str, str] = {}
        origins: set[DataOrigin] = set()
        is_synth = False
        avail_list: list[datetime] = []
        obs_list: list[datetime] = []
        missing_status: RegimeInferenceStatus | None = None
        missing_reason: str | None = None

        for fid in required_fids:
            try:
                obs = feature_vector.get(fid)
            except Exception as exc:
                raise RegimeValidationError(
                    f"Required R1 feature '{fid}' missing from FeatureVector."
                ) from exc
            fvers[fid] = obs.version
            origins.update(obs.provenance.source_data_origins)
            is_synth = is_synth or obs.provenance.is_synthetic_source
            if obs.available_at_utc is not None:
                if obs.available_at_utc > inf_ts:
                    raise RegimeCausalityError(
                        f"Feature '{fid}' available_at_utc exceeds inference timestamp."
                    )
                avail_list.append(obs.available_at_utc)
            if obs.observation_timestamp_utc is not None:
                obs_list.append(obs.observation_timestamp_utc)
            if (
                missing_status is None
                and fid in (self._config.vol_feature_id, self._config.vol_ratio_feature_id)
                and (obs.status != FeatureObservationStatus.VALID or obs.value is None)
            ):
                missing_status = (
                    RegimeInferenceStatus.ABSTAINED_WARMUP
                    if obs.status == FeatureObservationStatus.WARMUP_INCOMPLETE
                    else RegimeInferenceStatus.ABSTAINED_MISSING_DATA
                )
                missing_reason = (
                    f"R1 abstained because feature '{fid}' has status {obs.status.value}."
                )

        first_obs = feature_vector.get(self._config.vol_feature_id)
        prov = RegimeProvenance(
            feature_versions=fvers,
            source_data_origins=tuple(sorted(origins, key=lambda o: o.value)),
            is_synthetic_source=is_synth or first_obs.provenance.is_synthetic_source,
            preprocessing_artifact_id=None,
            model_artifact_id=self._artifact_id,
            is_out_of_sample=not is_burn_in,
        )

        if missing_status is not None:
            res = RegimeInferenceResult(
                canonical_instrument_id=feature_vector.canonical_instrument_id,
                observation_timestamp_utc=obs_list[-1] if obs_list else None,
                available_at_utc=avail_list[-1] if avail_list else None,
                inference_timestamp_utc=inf_ts,
                model_family=RegimeModelFamily.RULE_HYSTERESIS,
                model_version=self._config.model_version,
                artifact_id=self._artifact_id,
                status=missing_status,
                reason=missing_reason,
                provenance=prov,
            )
            return res, state

        vol_val = validate_finite_float(
            feature_vector.get(self._config.vol_feature_id).value,
            self._config.vol_feature_id,
        )
        ratio_val = validate_finite_float(
            feature_vector.get(self._config.vol_ratio_feature_id).value,
            self._config.vol_ratio_feature_id,
        )
        trend_desc = self._classify_trend(feature_vector)

        target_regime, req_bars, hold_note = self._evaluate_candidate_target(
            state.active_regime, vol_val, ratio_val, initialized=state.initialized
        )

        transition_occurred = False
        uncertainty_reason = hold_note
        if not state.initialized and self._config.initialize_from_first_valid:
            new_regime = target_regime
            next_state = RuleHysteresisState(
                active_regime=new_regime,
                pending_target=None,
                pending_count=0,
                dwell_bars=1,
                initialized=True,
            )
        elif target_regime == state.active_regime:
            new_regime = state.active_regime
            next_state = RuleHysteresisState(
                active_regime=new_regime,
                pending_target=None,
                pending_count=0,
                dwell_bars=state.dwell_bars + 1,
                initialized=True,
            )
        else:
            count = state.pending_count + 1 if state.pending_target == target_regime else 1
            if count >= req_bars:
                new_regime = target_regime
                transition_occurred = True
                next_state = RuleHysteresisState(
                    active_regime=new_regime,
                    pending_target=None,
                    pending_count=0,
                    dwell_bars=1,
                    initialized=True,
                )
            else:
                new_regime = state.active_regime
                uncertainty_reason = (
                    f"Pending hysteresis confirmation ({count}/{req_bars}) "
                    f"toward {target_regime.value}."
                )
                next_state = RuleHysteresisState(
                    active_regime=new_regime,
                    pending_target=target_regime,
                    pending_count=count,
                    dwell_bars=state.dwell_bars + 1,
                    initialized=True,
                )

        canon_idx = _LABEL_TO_INDEX[new_regime]
        probs = tuple(1.0 if i == canon_idx else 0.0 for i in range(3))
        prob_vec = RegimeProbabilityVector(
            canonical_labels=_RULE_CANON_LABELS,
            probabilities=probs,
            raw_state_probabilities={
                _RAW_STATE_NAMES[k]: probs[_LABEL_TO_INDEX[k]] for k in _RULE_CANON_LABELS
            },
            is_hard_rule_indicator=True,
        )
        max_avail = extract_feature_vector_availability_utc(feature_vector)
        res = RegimeInferenceResult(
            canonical_instrument_id=feature_vector.canonical_instrument_id,
            observation_timestamp_utc=max(obs_list),
            available_at_utc=max_avail,
            inference_timestamp_utc=inf_ts,
            model_family=RegimeModelFamily.RULE_HYSTERESIS,
            model_version=self._config.model_version,
            artifact_id=self._artifact_id,
            status=(
                RegimeInferenceStatus.VALID_BURN_IN if is_burn_in else RegimeInferenceStatus.VALID
            ),
            raw_state_id=_RAW_STATE_NAMES[new_regime],
            canonical_state_id=canon_idx,
            canonical_label=new_regime,
            trend_descriptor=trend_desc,
            probability_vector=prob_vec,
            most_likely_regime=new_regime,
            model_reported_max_probability=1.0,
            posterior_entropy=0.0,
            is_uncertain=next_state.pending_target is not None,
            uncertainty_reason=uncertainty_reason,
            transition_occurred=transition_occurred,
            dwell_bars=next_state.dwell_bars,
            is_forward_filtered=True,
            provenance=prov,
        )
        return res, next_state

    def infer_series(
        self,
        feature_vectors: Sequence[FeatureVector],
        *,
        initial_state: RuleHysteresisState | None = None,
    ) -> RegimeInferenceSeries:
        """Run deterministic sequential causal inference over ordered FeatureVectors."""
        if not feature_vectors:
            raise RegimeValidationError("infer_series requires at least one FeatureVector.")
        state = initial_state if initial_state is not None else self.initial_state()
        results: list[RegimeInferenceResult] = []
        transitions: list[RegimeTransitionEvent] = []
        last_valid: RegimeInferenceResult | None = None

        for vec in feature_vectors:
            prev_dwell = state.dwell_bars
            res, state = self.infer_step(vec, prior_state=state)
            results.append(res)
            if (
                res.transition_occurred
                and last_valid is not None
                and last_valid.canonical_label is not None
                and res.canonical_label is not None
                and last_valid.raw_state_id is not None
                and res.raw_state_id is not None
                and res.available_at_utc is not None
            ):
                transitions.append(
                    RegimeTransitionEvent(
                        canonical_instrument_id=res.canonical_instrument_id,
                        transition_timestamp_utc=res.inference_timestamp_utc,
                        available_at_utc=res.available_at_utc,
                        from_raw_state_id=last_valid.raw_state_id,
                        to_raw_state_id=res.raw_state_id,
                        from_regime=last_valid.canonical_label,
                        to_regime=res.canonical_label,
                        prior_dwell_bars=max(prev_dwell, 1),
                        post_transition_probability=1.0,
                    )
                )
            if res.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN):
                last_valid = res

        diag = compute_regime_diagnostics(results, canonical_labels=_RULE_CANON_LABELS)
        if diag.valid_observations == len(results):
            s_status = RegimeSeriesStatus.SUCCESS
        elif diag.valid_observations == 0:
            s_status = RegimeSeriesStatus.FAILED
        else:
            s_status = RegimeSeriesStatus.PARTIAL_ABSTAINED

        return RegimeInferenceSeries(
            canonical_instrument_id=feature_vectors[0].canonical_instrument_id,
            model_family=RegimeModelFamily.RULE_HYSTERESIS,
            model_version=self._config.model_version,
            artifact_id=self._artifact_id,
            status=s_status,
            results=tuple(results),
            transitions=tuple(transitions),
            diagnostics=diag,
            series_checksum_sha256=compute_series_checksum(results),
        )

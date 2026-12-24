"""Causal historical label builder for OptionsLab Phase 11.4 supervised forecasting."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from datetime import datetime, timedelta

from core.enums import BarInterval
from market_data.historical.calendars import (
    HistoricalExchangeCalendar,
    build_nse_default_session_calendar,
)
from market_data.historical.enums import CorporateActionType, DataOrigin
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import HistoricalPriceBar
from market_data.historical.storage import HistoricalQueryFilter, HistoricalRepository
from market_data.instruments import InstrumentStatus
from ml.features.enums import MissingDataPolicy, PriceSeriesBasis
from ml.targets.enums import TargetFamily, TargetObservationStatus, TargetUnit
from ml.targets.exceptions import (
    TargetCausalityError,
    TargetMissingDataError,
    TargetValidationError,
)
from ml.targets.models import (
    DEFAULT_TARGET_CATALOG,
    TargetCatalog,
    TargetObservation,
    TargetProvenance,
    TargetSeries,
    TargetSpecification,
)

__all__ = [
    "build_target_series_from_bars",
    "build_target_series_from_repository",
]

_CAPITAL_ACTIONS: frozenset[CorporateActionType] = frozenset(
    {
        CorporateActionType.SPLIT,
        CorporateActionType.REVERSE_SPLIT,
        CorporateActionType.BONUS,
        CorporateActionType.RIGHTS,
        CorporateActionType.MERGER,
        CorporateActionType.DEMERGER,
        CorporateActionType.EXTRAORDINARY_DIVIDEND,
    }
)

_INTRADAY_DELTAS: dict[BarInterval, timedelta] = {
    BarInterval.ONE_MINUTE: timedelta(minutes=1),
    BarInterval.FIVE_MINUTES: timedelta(minutes=5),
    BarInterval.FIFTEEN_MINUTES: timedelta(minutes=15),
    BarInterval.ONE_HOUR: timedelta(hours=1),
}


def _provenance_for_bars(bars: Sequence[HistoricalPriceBar]) -> TargetProvenance:
    if not bars:
        dig = hashlib.sha256(b"[]").hexdigest()
        return TargetProvenance(input_checksum_sha256=dig)
    ds_ids = tuple(sorted({b.provenance.dataset_id for b in bars if b.provenance.dataset_id}))
    srcs = tuple(sorted({b.provenance.source for b in bars}))
    origins = tuple(sorted({b.provenance.data_origin for b in bars}, key=lambda o: o.value))
    is_synth = any(
        o
        in (
            DataOrigin.SYNTHETIC,
            DataOrigin.RECONSTRUCTED,
            DataOrigin.INTERPOLATED,
            DataOrigin.ESTIMATED,
        )
        for o in origins
    )
    payload = [
        {
            "obs": b.observation_timestamp_utc.isoformat(),
            "avail": b.available_at_utc.isoformat(),
            "c": str(b.close),
            "ac": str(b.adjusted_close) if b.adjusted_close is not None else None,
        }
        for b in bars
    ]
    dig = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return TargetProvenance(
        source_dataset_ids=ds_ids,
        source_names=srcs,
        source_data_origins=origins,
        source_record_count=len(bars),
        is_synthetic_source=is_synth,
        corporate_action_policy_checked=True,
        input_checksum_sha256=dig,
    )


def _price_from_bar(bar: HistoricalPriceBar, basis: PriceSeriesBasis) -> float | None:
    raw = bar.adjusted_close if basis == PriceSeriesBasis.ADJUSTED_CLOSE else bar.close
    if raw is None:
        return None
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def build_target_series_from_bars(
    bars: Sequence[HistoricalPriceBar],
    *,
    canonical_instrument_id: str,
    decision_timestamps_utc: Sequence[datetime],
    spec: TargetSpecification,
    catalog: TargetCatalog = DEFAULT_TARGET_CATALOG,
    calendar: HistoricalExchangeCalendar | None = None,
    enforce_exchange_calendar: bool = True,
    instrument_version: HistoricalInstrumentVersion | None = None,
    instrument_versions: Sequence[HistoricalInstrumentVersion] = (),
) -> TargetSeries:
    """Construct realized target labels `(t_obs, t_issue, t_start, t_end, t_label)`.

    NOTE: This builder runs on an offline historical bar sequence ONLY to assemble supervised
    labels `y_t` alongside exact `label_available_at_utc`. Training pipelines MUST filter every
    sample through `label_available_at_utc <= training_cutoff_utc` and Phase 10.8 purging!
    """
    catalog.validate_specification(spec)
    if not bars:
        raise TargetMissingDataError("Cannot construct target series from empty historical bars.")
    if not decision_timestamps_utc:
        raise TargetValidationError("decision_timestamps_utc cannot be empty.")

    ordered_bars = tuple(sorted(bars, key=lambda b: b.observation_timestamp_utc))
    for i in range(1, len(ordered_bars)):
        if (
            ordered_bars[i].observation_timestamp_utc
            == ordered_bars[i - 1].observation_timestamp_utc
        ):
            raise TargetValidationError("Duplicate bar observation_timestamp_utc in target bars.")
    for b in ordered_bars:
        if b.canonical_instrument_id != canonical_instrument_id:
            raise TargetValidationError(
                f"Bar instrument '{b.canonical_instrument_id}' "
                f"mismatches '{canonical_instrument_id}'."
            )
        if b.interval != spec.sampling_interval:
            raise TargetValidationError(
                f"Bar interval {b.interval.value} mismatches "
                f"target spec {spec.sampling_interval.value}."
            )

    adj_flags = {b.provenance.is_adjusted for b in ordered_bars}
    if len(adj_flags) > 1:
        raise TargetValidationError("Cannot mix adjusted and unadjusted bars in target series.")
    if spec.price_basis == PriceSeriesBasis.ADJUSTED_CLOSE and not next(iter(adj_flags)):
        raise TargetValidationError(
            "Target configured for ADJUSTED_CLOSE but bars have is_adjusted=False."
        )
    if spec.price_basis == PriceSeriesBasis.UNADJUSTED_CLOSE and next(iter(adj_flags)):
        raise TargetValidationError(
            "Target configured for UNADJUSTED_CLOSE but bars carry is_adjusted=True."
        )

    cal = (
        calendar
        if calendar is not None
        else (build_nse_default_session_calendar() if enforce_exchange_calendar else None)
    )
    sorted_decisions = tuple(sorted(decision_timestamps_utc))
    for idx in range(1, len(sorted_decisions)):
        if sorted_decisions[idx] <= sorted_decisions[idx - 1]:
            raise TargetCausalityError("decision_timestamps_utc must strictly increase.")

    allowed_q = set(spec.allowed_quality_statuses)
    cap_versions = list(instrument_versions)
    if instrument_version is not None:
        cap_versions.append(instrument_version)
    lineage_ids: set[str] = {canonical_instrument_id}
    lineage_changed = True
    while lineage_changed:
        lineage_changed = False
        for v in cap_versions:
            prev_id = v.revision_link.previous_canonical_id if v.revision_link is not None else None
            if prev_id is None:
                continue
            if v.canonical_instrument_id in lineage_ids and prev_id not in lineage_ids:
                lineage_ids.add(prev_id)
                lineage_changed = True
            elif prev_id in lineage_ids and v.canonical_instrument_id not in lineage_ids:
                lineage_ids.add(v.canonical_instrument_id)
                lineage_changed = True

    cap_action_records: list[tuple[datetime, bool]] = [
        (
            (v.revision_link.effective_at_utc or v.effective_from_utc),
            v.revision_link.adjustment_factor is not None,
        )
        for v in cap_versions
        if v.canonical_instrument_id in lineage_ids
        and v.revision_link is not None
        and v.revision_link.action_type in _CAPITAL_ACTIONS
    ]
    obs_out: list[TargetObservation] = []

    for issue_ts in sorted_decisions:
        # Optional instrument lifecycle enforcement scoped strictly to target canonical ID
        if cap_versions:
            matching_vers = [
                v
                for v in cap_versions
                if v.canonical_instrument_id == canonical_instrument_id
                and v.is_visible_at(issue_ts)
            ]
            ver_to_check = matching_vers[0] if matching_vers else None
            if ver_to_check is not None and ver_to_check.status != InstrumentStatus.ACTIVE:
                msg = (
                    f"Instrument '{canonical_instrument_id}' has non-ACTIVE status "
                    f"{ver_to_check.status.value} at {issue_ts.isoformat()}."
                )
                if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                    raise TargetMissingDataError(msg)
                obs_out.append(
                    TargetObservation(
                        target_id=spec.target_id,
                        version=spec.version,
                        canonical_instrument_id=canonical_instrument_id,
                        observation_timestamp_utc=issue_ts,
                        issue_timestamp_utc=issue_ts,
                        value=None,
                        unit=spec.unit,
                        status=TargetObservationStatus.LIFECYCLE_BLOCKED,
                        reason=msg,
                        provenance=_provenance_for_bars(()),
                    )
                )
                continue

        # Locate latest causal anchor bar available at or before issue_ts
        anchor_idx: int | None = None
        for bi, b in enumerate(ordered_bars):
            if b.available_at_utc <= issue_ts and b.observation_timestamp_utc <= issue_ts:
                anchor_idx = bi
            elif b.observation_timestamp_utc > issue_ts:
                break

        if anchor_idx is None:
            if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                raise TargetMissingDataError(
                    f"No causal anchor bar available by issue time {issue_ts.isoformat()}."
                )
            obs_out.append(
                TargetObservation(
                    target_id=spec.target_id,
                    version=spec.version,
                    canonical_instrument_id=canonical_instrument_id,
                    observation_timestamp_utc=issue_ts,
                    issue_timestamp_utc=issue_ts,
                    value=None,
                    unit=spec.unit,
                    status=TargetObservationStatus.MISSING_ENDPOINT_BAR,
                    reason="No causal anchor bar available by issue_timestamp_utc.",
                    provenance=_provenance_for_bars(()),
                )
            )
            continue

        anchor_bar = ordered_bars[anchor_idx]
        obs_ts = anchor_bar.observation_timestamp_utc
        start_idx = anchor_idx + spec.execution_lag_bars
        end_idx = start_idx + spec.horizon_bars

        if end_idx >= len(ordered_bars):
            msg = (
                f"Insufficient future horizon bars for issue {issue_ts.isoformat()} "
                f"(need index {end_idx}, have {len(ordered_bars) - 1})."
            )
            if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                raise TargetMissingDataError(msg)
            obs_out.append(
                TargetObservation(
                    target_id=spec.target_id,
                    version=spec.version,
                    canonical_instrument_id=canonical_instrument_id,
                    observation_timestamp_utc=obs_ts,
                    issue_timestamp_utc=issue_ts,
                    value=None,
                    unit=spec.unit,
                    status=TargetObservationStatus.MISSING_ENDPOINT_BAR,
                    reason=msg,
                    provenance=_provenance_for_bars((anchor_bar,)),
                )
            )
            continue

        win_bars = ordered_bars[start_idx : end_idx + 1]
        start_bar = win_bars[0]
        end_bar = win_bars[-1]
        win_prov = _provenance_for_bars(win_bars)

        if start_bar.observation_timestamp_utc < issue_ts or (
            start_bar.observation_timestamp_utc == issue_ts
            and start_bar.available_at_utc > issue_ts
        ):
            msg = (
                f"execution_lag_bars={spec.execution_lag_bars} placed target_start_utc "
                f"({start_bar.observation_timestamp_utc.isoformat()}) before or before "
                f"publication of issue_ts ({issue_ts.isoformat()})."
            )
            if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                raise TargetCausalityError(msg)
            obs_out.append(
                TargetObservation(
                    target_id=spec.target_id,
                    version=spec.version,
                    canonical_instrument_id=canonical_instrument_id,
                    observation_timestamp_utc=obs_ts,
                    issue_timestamp_utc=issue_ts,
                    value=None,
                    unit=spec.unit,
                    status=TargetObservationStatus.MISSING_ENDPOINT_BAR,
                    reason=msg,
                    provenance=win_prov,
                )
            )
            continue

        # Quality check across horizon bars
        bad_q = [b.quality_status for b in win_bars if b.quality_status not in allowed_q]
        if bad_q:
            msg = f"Disallowed bar quality {[q.value for q in bad_q]} inside horizon."
            if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                raise TargetMissingDataError(msg)
            obs_out.append(
                TargetObservation(
                    target_id=spec.target_id,
                    version=spec.version,
                    canonical_instrument_id=canonical_instrument_id,
                    observation_timestamp_utc=obs_ts,
                    issue_timestamp_utc=issue_ts,
                    value=None,
                    unit=spec.unit,
                    status=TargetObservationStatus.MISSING_ENDPOINT_BAR,
                    reason=msg,
                    provenance=win_prov,
                )
            )
            continue

        # Calendar & interval continuity check across full span [anchor_idx..end_idx]
        span_bars = ordered_bars[anchor_idx : end_idx + 1]
        if cal is not None:
            dates_s = [cal.local_date(b.observation_timestamp_utc) for b in span_bars]
            gap_found = any(not cal.is_trading_day(d) for d in dates_s)
            if not gap_found:
                if spec.sampling_interval == BarInterval.ONE_DAY:
                    for di in range(1, len(dates_s)):
                        if cal.next_trading_day(dates_s[di - 1]) != dates_s[di]:
                            gap_found = True
                            break
                elif spec.sampling_interval in (BarInterval.ONE_WEEK, BarInterval.ONE_MONTH):
                    min_d, max_d = (
                        (4, 10) if spec.sampling_interval == BarInterval.ONE_WEEK else (24, 35)
                    )
                    for di in range(1, len(dates_s)):
                        delta_d = (dates_s[di] - dates_s[di - 1]).days
                        if delta_d < min_d or delta_d > max_d:
                            gap_found = True
                            break
                else:
                    step = _INTRADAY_DELTAS.get(spec.sampling_interval)
                    if step is not None:
                        for di in range(1, len(span_bars)):
                            if dates_s[di] == dates_s[di - 1]:
                                if (
                                    span_bars[di].observation_timestamp_utc
                                    - span_bars[di - 1].observation_timestamp_utc
                                ) != step:
                                    gap_found = True
                                    break
                            elif cal.next_trading_day(dates_s[di - 1]) != dates_s[di]:
                                gap_found = True
                                break
            if gap_found:
                msg = (
                    "Missing trading session or non-trading bar in target window at "
                    f"{issue_ts.isoformat()}."
                )
                if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                    raise TargetMissingDataError(msg)
                obs_out.append(
                    TargetObservation(
                        target_id=spec.target_id,
                        version=spec.version,
                        canonical_instrument_id=canonical_instrument_id,
                        observation_timestamp_utc=obs_ts,
                        issue_timestamp_utc=issue_ts,
                        value=None,
                        unit=spec.unit,
                        status=TargetObservationStatus.MISSING_SESSION,
                        reason=msg,
                        provenance=win_prov,
                    )
                )
                continue

        # Check unadjusted horizon OR unverified adjusted capital action crossing window
        if cap_action_records:
            if spec.price_basis == PriceSeriesBasis.UNADJUSTED_CLOSE:
                crossing = [
                    eff_at
                    for eff_at, _ in cap_action_records
                    if start_bar.observation_timestamp_utc
                    < eff_at
                    <= end_bar.observation_timestamp_utc
                ]
                ca_msg = (
                    f"Unadjusted horizon crosses capital action at {crossing[0].isoformat()}."
                    if crossing
                    else None
                )
            else:
                unverified = [
                    eff_at
                    for eff_at, has_factor in cap_action_records
                    if not has_factor
                    and start_bar.observation_timestamp_utc
                    < eff_at
                    <= end_bar.observation_timestamp_utc
                ]
                ca_msg = (
                    f"Adjusted horizon crosses capital action without adjustment_factor at "
                    f"{unverified[0].isoformat()}."
                    if unverified
                    else None
                )
            if ca_msg is not None:
                if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                    raise TargetMissingDataError(ca_msg)
                obs_out.append(
                    TargetObservation(
                        target_id=spec.target_id,
                        version=spec.version,
                        canonical_instrument_id=canonical_instrument_id,
                        observation_timestamp_utc=obs_ts,
                        issue_timestamp_utc=issue_ts,
                        value=None,
                        unit=spec.unit,
                        status=TargetObservationStatus.CORPORATE_ACTION_UNVERIFIED,
                        reason=ca_msg,
                        provenance=win_prov,
                    )
                )
                continue

        prices = [_price_from_bar(b, spec.price_basis) for b in win_bars]
        if any(p is None for p in prices):
            msg = "Invalid or missing close/adjusted price inside target horizon."
            if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                raise TargetMissingDataError(msg)
            obs_out.append(
                TargetObservation(
                    target_id=spec.target_id,
                    version=spec.version,
                    canonical_instrument_id=canonical_instrument_id,
                    observation_timestamp_utc=obs_ts,
                    issue_timestamp_utc=issue_ts,
                    value=None,
                    unit=spec.unit,
                    status=TargetObservationStatus.INVALID_PRICE,
                    reason=msg,
                    provenance=win_prov,
                )
            )
            continue

        clean_p = [float(p) for p in prices if p is not None]
        label_avail = max(b.available_at_utc for b in win_bars)

        if spec.family == TargetFamily.FWD_LOG_RETURN:
            val = math.log(clean_p[-1] / clean_p[0])
        elif spec.family == TargetFamily.DIR_UP_DOWN:
            log_ret = math.log(clean_p[-1] / clean_p[0])
            val = 1.0 if log_ret > spec.cost_threshold else 0.0
        else:
            # FWD_REALIZED_VOL
            sq_sum = 0.0
            for k in range(1, len(clean_p)):
                rk = math.log(clean_p[k] / clean_p[k - 1])
                sq_sum += rk * rk
            rv = (spec.annualization_factor / float(spec.horizon_bars)) * sq_sum
            if spec.unit == TargetUnit.ANNUALIZED_VOLATILITY:
                val = math.sqrt(max(rv, 0.0))
            elif spec.unit == TargetUnit.ANNUALIZED_VARIANCE:
                val = rv
            else:
                val = math.log(max(rv, spec.variance_floor))

        obs_out.append(
            TargetObservation(
                target_id=spec.target_id,
                version=spec.version,
                canonical_instrument_id=canonical_instrument_id,
                observation_timestamp_utc=obs_ts,
                issue_timestamp_utc=issue_ts,
                target_start_utc=start_bar.observation_timestamp_utc,
                target_end_utc=end_bar.observation_timestamp_utc,
                label_available_at_utc=label_avail,
                value=val,
                unit=spec.unit,
                status=TargetObservationStatus.VALID,
                provenance=win_prov,
            )
        )

    return TargetSeries.from_observations(spec=spec, observations=obs_out)


def build_target_series_from_repository(
    repository: HistoricalRepository,
    *,
    canonical_instrument_id: str,
    decision_timestamps_utc: Sequence[datetime],
    spec: TargetSpecification,
    catalog: TargetCatalog = DEFAULT_TARGET_CATALOG,
    calendar: HistoricalExchangeCalendar | None = None,
    enforce_exchange_calendar: bool = True,
    instrument_version: HistoricalInstrumentVersion | None = None,
) -> TargetSeries:
    """Offline evaluation-only label loader querying `HistoricalRepository` for realized bars."""
    flt = HistoricalQueryFilter(
        canonical_instrument_id=canonical_instrument_id,
        interval=spec.sampling_interval,
        limit=25_000,
    )
    bars = repository.query_price_bars(flt)
    inst_vers: Sequence[HistoricalInstrumentVersion] = ()
    if instrument_version is None:
        direct_vers = repository.query_instrument_versions(
            HistoricalQueryFilter(
                canonical_instrument_id=canonical_instrument_id,
                limit=500,
            )
        )
        if direct_vers and getattr(direct_vers[0], "underlying_id", None):
            inst_vers = repository.query_instrument_versions(
                HistoricalQueryFilter(
                    underlying_id=direct_vers[0].underlying_id,
                    limit=500,
                )
            )
        else:
            inst_vers = direct_vers
    return build_target_series_from_bars(
        bars,
        canonical_instrument_id=canonical_instrument_id,
        decision_timestamps_utc=decision_timestamps_utc,
        spec=spec,
        catalog=catalog,
        calendar=calendar,
        enforce_exchange_calendar=enforce_exchange_calendar,
        instrument_version=instrument_version,
        instrument_versions=inst_vers,
    )

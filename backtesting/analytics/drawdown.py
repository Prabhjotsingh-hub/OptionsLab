"""External-flow-neutral drawdown, high-water mark, episode & recovery analytics."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from backtesting.accounting.models import CashLedgerEntry, EquityCurvePoint
from backtesting.analytics._common import (
    MAX_DRAWDOWN_EPISODES,
    isolated_analytics_decimal_context,
)
from backtesting.analytics.enums import AnalyticsWarningCode, MetricAvailabilityStatus
from backtesting.analytics.exceptions import (
    AnalyticsResourceLimitError,
    AnalyticsValidationError,
)
from backtesting.analytics.models import (
    AnalyticsConfig,
    DrawdownEpisode,
    DrawdownPoint,
    DrawdownSummary,
    MetricValue,
    ReturnSeriesSummary,
    RollingDrawdownPoint,
)
from backtesting.analytics.returns import compute_cash_flow_aware_returns

__all__ = ["compute_drawdown_summary", "compute_drawdowns_from_equity"]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_DAY_SECONDS = Decimal("86400")


def compute_drawdown_summary(
    return_summary: ReturnSeriesSummary,
    *,
    config: AnalyticsConfig | None = None,
) -> DrawdownSummary:
    """Compute peak-to-trough drawdowns, durations, recovery & time under water."""
    if not isinstance(return_summary, ReturnSeriesSummary):
        raise AnalyticsValidationError("return_summary must be ReturnSeriesSummary.")
    cfg = config if config is not None else AnalyticsConfig()
    periods = return_summary.periods
    if return_summary.observation_count == 0 or return_summary.start_utc is None:
        reason = "No equity marks available for drawdown computation."
        return DrawdownSummary(
            max_drawdown_fraction=MetricValue(
                metric_name="max_drawdown_fraction",
                value=None,
                status=MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason=reason,
                unit="ratio",
                formula="max((H_t - W_t) / H_t)",
            ),
            max_monetary_drawdown=MetricValue(
                metric_name="max_monetary_drawdown",
                value=None,
                status=MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason=reason,
                unit="currency",
                formula="max(P_peak - P_t)",
            ),
            max_drawdown_duration_days=_ZERO,
            max_recovery_duration_days=None,
            total_time_under_water_days=_ZERO,
            time_under_water_ratio=MetricValue(
                metric_name="time_under_water_ratio",
                value=None,
                status=MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason=reason,
                unit="ratio",
                formula="time_under_water_days / total_calendar_days",
            ),
            current_drawdown_fraction=MetricValue(
                metric_name="current_drawdown_fraction",
                value=None,
                status=MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason=reason,
                unit="ratio",
                formula="(H_T - W_T) / H_T",
            ),
            is_currently_under_water=False,
            episode_count=0,
            episodes=(),
            points=(),
            rolling_drawdowns=(),
            warnings=return_summary.warnings,
        )

    warnings: list[AnalyticsWarningCode] = list(return_summary.warnings)

    with isolated_analytics_decimal_context():
        w0 = (
            _ONE
            if not (
                return_summary.initial_equity is not None and return_summary.initial_equity <= _ZERO
            )
            else _ZERO
        )
        pts: list[DrawdownPoint] = [
            DrawdownPoint(
                point_index=0,
                as_of_utc=return_summary.start_utc,
                wealth_index=w0,
                high_water_mark_wealth=w0,
                drawdown_fraction=_ZERO,
                cumulative_investment_pnl=_ZERO,
                high_water_mark_pnl=_ZERO,
                monetary_drawdown=_ZERO,
                unvalued_position_count=0,
            )
        ]

        hwm_w = w0
        hwm_pnl = _ZERO

        # Active episode tracking
        in_ep = False
        ep_peak_utc: datetime = return_summary.start_utc
        ep_peak_w = w0
        ep_trough_utc: datetime = return_summary.start_utc
        ep_trough_w = w0
        ep_max_dd = _ZERO
        ep_max_mon_dd = _ZERO
        ep_obs_count = 0
        episodes: list[DrawdownEpisode] = []

        for p in periods:
            cur_w = p.cumulative_wealth_index if p.cumulative_wealth_index is not None else _ZERO
            cur_pnl = p.cumulative_investment_pnl

            if cur_w > hwm_w:
                hwm_w = cur_w
            if cur_pnl > hwm_pnl:
                hwm_pnl = cur_pnl

            if hwm_w > _ZERO:
                dd_frac = max(_ZERO, (hwm_w - cur_w) / hwm_w)
            else:
                dd_frac = _ONE if cur_w <= _ZERO else _ZERO
            mon_dd = max(_ZERO, hwm_pnl - cur_pnl)

            pts.append(
                DrawdownPoint(
                    point_index=p.period_index,
                    as_of_utc=p.end_utc,
                    wealth_index=cur_w,
                    high_water_mark_wealth=hwm_w,
                    drawdown_fraction=dd_frac,
                    cumulative_investment_pnl=cur_pnl,
                    high_water_mark_pnl=hwm_pnl,
                    monetary_drawdown=mon_dd,
                    unvalued_position_count=p.unvalued_position_count,
                )
            )

            # Close or open episode cleanly
            if dd_frac > _ZERO:
                if not in_ep:
                    in_ep = True
                    ep_peak_utc = pts[-2].as_of_utc
                    ep_peak_w = pts[-2].high_water_mark_wealth
                    ep_trough_utc = p.end_utc
                    ep_trough_w = cur_w
                    ep_max_dd = dd_frac
                    ep_max_mon_dd = mon_dd
                    ep_obs_count = 1
                else:
                    ep_obs_count += 1
                    if dd_frac > ep_max_dd:
                        ep_max_dd = dd_frac
                        ep_trough_utc = p.end_utc
                        ep_trough_w = cur_w
                    if mon_dd > ep_max_mon_dd:
                        ep_max_mon_dd = mon_dd
            elif in_ep:
                # Recovered cleanly back to >= prior high-water mark at p.end_utc
                if len(episodes) >= MAX_DRAWDOWN_EPISODES:
                    raise AnalyticsResourceLimitError("episodes exceeds MAX_DRAWDOWN_EPISODES.")
                ttt_days = (
                    Decimal(int((ep_trough_utc - ep_peak_utc).total_seconds())) / _DAY_SECONDS
                )
                rec_days = Decimal(int((p.end_utc - ep_trough_utc).total_seconds())) / _DAY_SECONDS
                tot_days = Decimal(int((p.end_utc - ep_peak_utc).total_seconds())) / _DAY_SECONDS
                episodes.append(
                    DrawdownEpisode(
                        episode_id=len(episodes) + 1,
                        peak_utc=ep_peak_utc,
                        trough_utc=ep_trough_utc,
                        recovery_utc=p.end_utc,
                        peak_wealth=ep_peak_w,
                        trough_wealth=ep_trough_w,
                        max_depth_fraction=ep_max_dd,
                        max_monetary_drawdown=ep_max_mon_dd,
                        time_to_trough_days=ttt_days,
                        recovery_duration_days=rec_days,
                        total_duration_days=tot_days,
                        observation_count_under_water=ep_obs_count,
                        is_recovered=True,
                    )
                )
                in_ep = False

        if in_ep:
            if len(episodes) >= MAX_DRAWDOWN_EPISODES:
                raise AnalyticsResourceLimitError("episodes exceeds MAX_DRAWDOWN_EPISODES.")
            last_utc = pts[-1].as_of_utc
            ttt_days = Decimal(int((ep_trough_utc - ep_peak_utc).total_seconds())) / _DAY_SECONDS
            tot_days = Decimal(int((last_utc - ep_peak_utc).total_seconds())) / _DAY_SECONDS
            episodes.append(
                DrawdownEpisode(
                    episode_id=len(episodes) + 1,
                    peak_utc=ep_peak_utc,
                    trough_utc=ep_trough_utc,
                    recovery_utc=None,
                    peak_wealth=ep_peak_w,
                    trough_wealth=ep_trough_w,
                    max_depth_fraction=ep_max_dd,
                    max_monetary_drawdown=ep_max_mon_dd,
                    time_to_trough_days=ttt_days,
                    recovery_duration_days=None,
                    total_duration_days=tot_days,
                    observation_count_under_water=ep_obs_count,
                    is_recovered=False,
                )
            )

        # Rolling trailing window drawdowns
        win = cfg.rolling_drawdown_window_points
        rolling: list[RollingDrawdownPoint] = []
        for idx, pt in enumerate(pts):
            lo_idx = max(0, idx - win + 1)
            sub_pts = pts[lo_idx : idx + 1]
            loc_hwm = _ZERO
            loc_max_dd = _ZERO
            for sp in sub_pts:
                if sp.wealth_index > loc_hwm:
                    loc_hwm = sp.wealth_index
                if loc_hwm > _ZERO:
                    d_local = max(_ZERO, (loc_hwm - sp.wealth_index) / loc_hwm)
                    if d_local > loc_max_dd:
                        loc_max_dd = d_local
            rolling.append(
                RollingDrawdownPoint(
                    as_of_utc=pt.as_of_utc,
                    window_points=len(sub_pts),
                    rolling_max_drawdown_fraction=loc_max_dd,
                )
            )

        total_tuw_days = sum((ep.total_duration_days for ep in episodes), _ZERO)
        max_dur_days = max((ep.total_duration_days for ep in episodes), default=_ZERO)
        recovered_durations = [
            ep.recovery_duration_days for ep in episodes if ep.recovery_duration_days is not None
        ]
        max_rec_days = max(recovered_durations) if recovered_durations else None

        deepest_ep = max(episodes, key=lambda ep: ep.max_depth_fraction, default=None)
        max_dd_val = deepest_ep.max_depth_fraction if deepest_ep else _ZERO
        max_mon_val = max((pt.monetary_drawdown for pt in pts), default=_ZERO)
        cur_dd = pts[-1].drawdown_fraction

        if return_summary.calendar_days > _ZERO:
            tuw_ratio = MetricValue(
                metric_name="time_under_water_ratio",
                value=total_tuw_days / return_summary.calendar_days,
                status=MetricAvailabilityStatus.COMPUTED,
                reason=None,
                unit="ratio",
                formula="time_under_water_days / total_calendar_days",
            )
        else:
            tuw_ratio = MetricValue(
                metric_name="time_under_water_ratio",
                value=None,
                status=MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason="Zero calendar duration prevents time-under-water ratio.",
                unit="ratio",
                formula="time_under_water_days / total_calendar_days",
            )

        return DrawdownSummary(
            max_drawdown_fraction=MetricValue(
                metric_name="max_drawdown_fraction",
                value=max_dd_val,
                status=MetricAvailabilityStatus.COMPUTED,
                reason=None,
                unit="ratio",
                formula="max((H_t - W_t) / H_t)",
            ),
            max_monetary_drawdown=MetricValue(
                metric_name="max_monetary_drawdown",
                value=max_mon_val,
                status=MetricAvailabilityStatus.COMPUTED,
                reason=None,
                unit="currency",
                formula="max(P_peak - P_t)",
            ),
            max_drawdown_peak_utc=deepest_ep.peak_utc if deepest_ep else None,
            max_drawdown_trough_utc=deepest_ep.trough_utc if deepest_ep else None,
            max_drawdown_recovery_utc=deepest_ep.recovery_utc if deepest_ep else None,
            max_drawdown_duration_days=max_dur_days,
            max_recovery_duration_days=max_rec_days,
            total_time_under_water_days=total_tuw_days,
            time_under_water_ratio=tuw_ratio,
            current_drawdown_fraction=MetricValue(
                metric_name="current_drawdown_fraction",
                value=cur_dd,
                status=MetricAvailabilityStatus.COMPUTED,
                reason=None,
                unit="ratio",
                formula="(H_T - W_T) / H_T",
            ),
            is_currently_under_water=in_ep,
            episode_count=len(episodes),
            episodes=tuple(episodes),
            points=tuple(pts),
            rolling_drawdowns=tuple(rolling),
            warnings=tuple(dict.fromkeys(warnings)),
        )


def compute_drawdowns_from_equity(
    equity_points: Sequence[EquityCurvePoint],
    *,
    config: AnalyticsConfig | None = None,
    cash_entries: Sequence[CashLedgerEntry] = (),
) -> DrawdownSummary:
    """Convenience wrapper computing cash-flow-neutral drawdowns from equity curve marks."""
    ret_summary = compute_cash_flow_aware_returns(
        equity_points, config=config, cash_entries=cash_entries
    )
    return compute_drawdown_summary(ret_summary, config=config)

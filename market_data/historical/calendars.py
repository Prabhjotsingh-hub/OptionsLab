"""Deterministic exchange trading calendars, IST/UTC conversions, and expiry resolution."""

from __future__ import annotations

from calendar import monthrange
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import TradingSessionStatus
from core.validators import validate_strict_date
from market_data.historical._common import (
    MAX_CALENDAR_DAYS,
    MAX_CALENDAR_OVERRIDES,
    MAX_EXPIRY_RULES,
    MAX_IDENTIFIER_LENGTH,
    MAX_TEXT_LENGTH,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_sequence_input,
    validate_strict_bool,
    validate_strict_int,
)
from market_data.historical.enums import ExpiryCadence
from market_data.historical.exceptions import (
    HistoricalCausalityError,
    HistoricalResourceLimitError,
    HistoricalValidationError,
)

__all__ = [
    "CalendarDayOverride",
    "ExchangeSessionWindow",
    "ExpiryScheduleRule",
    "HistoricalExchangeCalendar",
    "build_nse_default_session_calendar",
]

_DEFAULT_NSE_MIN_DATE = date(2000, 1, 1)
_DEFAULT_NSE_MAX_DATE = date(2035, 12, 31)


def _validate_session_status(value: object) -> TradingSessionStatus:
    if isinstance(value, TradingSessionStatus):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "session_status", uppercase=True)
        try:
            return TradingSessionStatus(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(
                f"Unsupported TradingSessionStatus: '{value}'."
            ) from exc
    raise HistoricalValidationError("session_status must be a TradingSessionStatus enum.")


def _validate_cadence(value: object) -> ExpiryCadence:
    if isinstance(value, ExpiryCadence):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "expiry_cadence", uppercase=True)
        try:
            return ExpiryCadence(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(f"Unsupported ExpiryCadence: '{value}'.") from exc
    raise HistoricalValidationError("expiry_cadence must be an ExpiryCadence enum.")


def _validate_local_time(value: object, field_name: str) -> time:
    if isinstance(value, datetime):
        raise HistoricalValidationError(f"{field_name} must be datetime.time, not datetime.")
    if isinstance(value, time):
        if value.tzinfo is not None:
            raise HistoricalValidationError(
                f"{field_name} must be exchange-local wall time without tzinfo."
            )
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        try:
            parsed = time.fromisoformat(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(
                f"{field_name} '{value}' is not a valid HH:MM[:SS] time."
            ) from exc
        if parsed.tzinfo is not None:
            raise HistoricalValidationError(f"{field_name} cannot embed a timezone offset.")
        return parsed
    raise HistoricalValidationError(f"{field_name} must be datetime.time or ISO time string.")


class ExchangeSessionWindow(BaseModel):
    """Exchange-local trading session interval within one calendar trading day."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_status: TradingSessionStatus
    start_local_time: time
    end_local_time: time

    @field_validator("session_status", mode="before")
    @classmethod
    def _validate_status(cls, value: object) -> TradingSessionStatus:
        return _validate_session_status(value)

    @field_validator("start_local_time", "end_local_time", mode="before")
    @classmethod
    def _validate_times(cls, value: object, info: Any) -> time:
        return _validate_local_time(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_window_order(self) -> ExchangeSessionWindow:
        if self.end_local_time <= self.start_local_time:
            raise HistoricalValidationError(
                f"Session end_local_time ({self.end_local_time.isoformat()}) must follow "
                f"start_local_time ({self.start_local_time.isoformat()})."
            )
        if self.session_status in (TradingSessionStatus.CLOSED, TradingSessionStatus.UNKNOWN):
            raise HistoricalValidationError(
                f"ExchangeSessionWindow cannot specify status '{self.session_status.value}'."
            )
        return self


class CalendarDayOverride(BaseModel):
    """Explicit holiday closure or special trading session (e.g., Muhurat/weekend session)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    calendar_date: date
    is_trading_day: bool
    reason: str
    special_sessions: tuple[ExchangeSessionWindow, ...] = ()
    known_as_of_utc: datetime | None = None

    @field_validator("calendar_date", mode="before")
    @classmethod
    def _validate_date(cls, value: object) -> date:
        try:
            return validate_strict_date(value, "calendar_date")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("is_trading_day", mode="before")
    @classmethod
    def _validate_flag(cls, value: object) -> bool:
        return validate_strict_bool(value, "is_trading_day")

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: object) -> str:
        return validate_bounded_text(value, "reason", max_length=MAX_TEXT_LENGTH)

    @field_validator("special_sessions", mode="before")
    @classmethod
    def _validate_sessions(cls, value: object) -> tuple[object, ...]:
        return validate_sequence_input(value, "special_sessions", max_items=16)

    @field_validator("known_as_of_utc", mode="before")
    @classmethod
    def _validate_known_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, "known_as_of_utc")

    @model_validator(mode="after")
    def _validate_override_consistency(self) -> CalendarDayOverride:
        if not self.is_trading_day and self.special_sessions:
            raise HistoricalValidationError(
                "Holiday/closed CalendarDayOverride cannot define special_sessions."
            )
        if self.special_sessions:
            ordered = tuple(sorted(self.special_sessions, key=lambda w: w.start_local_time))
            for idx in range(1, len(ordered)):
                if ordered[idx].start_local_time < ordered[idx - 1].end_local_time:
                    raise HistoricalValidationError(
                        "CalendarDayOverride special_sessions contain overlapping intervals."
                    )
            object.__setattr__(self, "special_sessions", ordered)
        return self


class ExpiryScheduleRule(BaseModel):
    """Effective-dated contract expiry day-of-week and holiday-shift rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    effective_from_date: date
    effective_to_date: date | None = None
    expiry_cadence: ExpiryCadence
    target_weekday: int
    holiday_shift: Literal["PREVIOUS_TRADING_DAY", "NEXT_TRADING_DAY"] = "PREVIOUS_TRADING_DAY"
    description: str

    @field_validator("rule_id", mode="before")
    @classmethod
    def _validate_rule_id(cls, value: object) -> str:
        return validate_bounded_text(value, "rule_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("effective_from_date", "effective_to_date", mode="before")
    @classmethod
    def _validate_dates(cls, value: object, info: Any) -> date | None:
        if value is None:
            return None
        try:
            return validate_strict_date(value, str(info.field_name))
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("expiry_cadence", mode="before")
    @classmethod
    def _validate_cadence(cls, value: object) -> ExpiryCadence:
        return _validate_cadence(value)

    @field_validator("target_weekday", mode="before")
    @classmethod
    def _validate_weekday(cls, value: object) -> int:
        return validate_strict_int(value, "target_weekday", minimum=0, maximum=6)

    @field_validator("description", mode="before")
    @classmethod
    def _validate_desc(cls, value: object) -> str:
        return validate_bounded_text(value, "description", max_length=MAX_TEXT_LENGTH)

    @model_validator(mode="after")
    def _validate_rule_dates(self) -> ExpiryScheduleRule:
        if self.effective_to_date is not None and self.effective_to_date < self.effective_from_date:
            raise HistoricalCausalityError(
                "ExpiryScheduleRule effective_to_date cannot precede effective_from_date."
            )
        if self.expiry_cadence not in (ExpiryCadence.WEEKLY, ExpiryCadence.MONTHLY):
            raise HistoricalValidationError(
                "ExpiryScheduleRule supports WEEKLY and MONTHLY cadences cleanly."
            )
        return self


class HistoricalExchangeCalendar(BaseModel):
    """Deterministic exchange calendar converting IST/local sessions to UTC cleanly.

    Explicitly tracks `is_authoritative_exchange_calendar` so user-configured or
    test calendars are never misrepresented as authoritative exchange holiday feeds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    calendar_id: str
    exchange: str
    timezone_name: str = "Asia/Kolkata"
    is_authoritative_exchange_calendar: bool = False
    regular_sessions: tuple[ExchangeSessionWindow, ...]
    weekend_weekdays: tuple[int, ...] = (5, 6)
    day_overrides: tuple[CalendarDayOverride, ...] = ()
    expiry_rules: tuple[ExpiryScheduleRule, ...] = ()
    valid_from_date: date
    valid_to_date: date

    @field_validator("calendar_id", "exchange", mode="before")
    @classmethod
    def _validate_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH, uppercase=True
        )

    @field_validator("timezone_name", mode="before")
    @classmethod
    def _validate_tz(cls, value: object) -> str:
        cleaned = validate_bounded_text(value, "timezone_name", max_length=64)
        try:
            ZoneInfo(cleaned)
        except ZoneInfoNotFoundError as exc:
            raise HistoricalValidationError(
                f"timezone_name '{cleaned}' is not a recognized IANA timezone."
            ) from exc
        return cleaned

    @field_validator("is_authoritative_exchange_calendar", mode="before")
    @classmethod
    def _validate_auth_flag(cls, value: object) -> bool:
        return validate_strict_bool(value, "is_authoritative_exchange_calendar")

    @field_validator("regular_sessions", mode="before")
    @classmethod
    def _validate_reg_sessions(cls, value: object) -> tuple[object, ...]:
        return validate_sequence_input(value, "regular_sessions", max_items=16, min_items=1)

    @field_validator("weekend_weekdays", mode="before")
    @classmethod
    def _validate_weekends(cls, value: object) -> tuple[int, ...]:
        raw = validate_sequence_input(value, "weekend_weekdays", max_items=7)
        vals = [validate_strict_int(v, "weekend_weekdays[]", minimum=0, maximum=6) for v in raw]
        if len(set(vals)) != len(vals):
            raise HistoricalValidationError("weekend_weekdays cannot contain duplicates.")
        return tuple(sorted(vals))

    @field_validator("day_overrides", mode="before")
    @classmethod
    def _validate_overrides(cls, value: object) -> tuple[object, ...]:
        return validate_sequence_input(value, "day_overrides", max_items=MAX_CALENDAR_OVERRIDES)

    @field_validator("expiry_rules", mode="before")
    @classmethod
    def _validate_rules(cls, value: object) -> tuple[object, ...]:
        return validate_sequence_input(value, "expiry_rules", max_items=MAX_EXPIRY_RULES)

    @field_validator("valid_from_date", "valid_to_date", mode="before")
    @classmethod
    def _validate_range_dates(cls, value: object, info: Any) -> date:
        try:
            return validate_strict_date(value, str(info.field_name))
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @model_validator(mode="after")
    def _validate_calendar_invariants(self) -> HistoricalExchangeCalendar:
        if self.valid_to_date < self.valid_from_date:
            raise HistoricalCausalityError("valid_to_date cannot precede valid_from_date.")
        if (self.valid_to_date - self.valid_from_date).days > MAX_CALENDAR_DAYS:
            raise HistoricalResourceLimitError(
                f"Calendar span exceeds MAX_CALENDAR_DAYS ({MAX_CALENDAR_DAYS})."
            )

        ordered_sessions = tuple(sorted(self.regular_sessions, key=lambda w: w.start_local_time))
        for idx in range(1, len(ordered_sessions)):
            if ordered_sessions[idx].start_local_time < ordered_sessions[idx - 1].end_local_time:
                raise HistoricalValidationError("regular_sessions contain overlapping intervals.")
        object.__setattr__(self, "regular_sessions", ordered_sessions)

        seen_dates: set[date] = set()
        for ov in self.day_overrides:
            if ov.calendar_date < self.valid_from_date or ov.calendar_date > self.valid_to_date:
                raise HistoricalValidationError(
                    f"CalendarDayOverride date {ov.calendar_date.isoformat()} lies outside "
                    f"[{self.valid_from_date.isoformat()}, {self.valid_to_date.isoformat()}]."
                )
            if ov.calendar_date in seen_dates:
                raise HistoricalValidationError(
                    f"Duplicate CalendarDayOverride for date {ov.calendar_date.isoformat()}."
                )
            seen_dates.add(ov.calendar_date)

        # Validate non-overlapping expiry rules per cadence
        by_cadence: dict[ExpiryCadence, list[ExpiryScheduleRule]] = {}
        for rule in self.expiry_rules:
            by_cadence.setdefault(rule.expiry_cadence, []).append(rule)
        for cadence, rules in by_cadence.items():
            ordered_r = sorted(rules, key=lambda r: r.effective_from_date)
            for idx in range(1, len(ordered_r)):
                prev = ordered_r[idx - 1]
                curr = ordered_r[idx]
                if (
                    prev.effective_to_date is None
                    or prev.effective_to_date >= curr.effective_from_date
                ):
                    raise HistoricalValidationError(
                        f"Overlapping {cadence.value} ExpiryScheduleRule definitions: "
                        f"'{prev.rule_id}' and '{curr.rule_id}'."
                    )
        return self

    @property
    def calendar_authority(
        self,
    ) -> Literal["AUTHORITATIVE_EXCHANGE_CALENDAR", "CONFIGURED_CALENDAR"]:
        """Return explicit provenance authority distinguishing configured vs exchange calendars."""
        return (
            "AUTHORITATIVE_EXCHANGE_CALENDAR"
            if self.is_authoritative_exchange_calendar
            else "CONFIGURED_CALENDAR"
        )

    def _override_for(
        self, d: date, known_as_of_utc: datetime | None
    ) -> CalendarDayOverride | None:
        cutoff = (
            validate_bounded_utc_timestamp(known_as_of_utc, "known_as_of_utc")
            if known_as_of_utc is not None
            else None
        )
        for ov in self.day_overrides:
            if ov.calendar_date == d:
                if (
                    cutoff is not None
                    and ov.known_as_of_utc is not None
                    and ov.known_as_of_utc > cutoff
                ):
                    return None
                return ov
        return None

    def _check_date_in_range(self, d: date) -> date:
        checked = validate_strict_date(d, "calendar_date")
        if checked < self.valid_from_date or checked > self.valid_to_date:
            raise HistoricalValidationError(
                f"Date {checked.isoformat()} lies outside calendar bounds "
                f"[{self.valid_from_date.isoformat()}, {self.valid_to_date.isoformat()}]."
            )
        return checked

    def is_trading_day(self, d: date, *, known_as_of_utc: datetime | None = None) -> bool:
        """Return True iff `d` is an active trading day according to overrides and weekends."""
        checked = self._check_date_in_range(d)
        ov = self._override_for(checked, known_as_of_utc)
        if ov is not None:
            return ov.is_trading_day
        return checked.weekday() not in self.weekend_weekdays

    def session_bounds_utc(
        self, d: date, *, known_as_of_utc: datetime | None = None
    ) -> tuple[tuple[TradingSessionStatus, datetime, datetime], ...]:
        """Convert exchange-local session intervals for date `d` into UTC `(start, end)` bounds."""
        checked = self._check_date_in_range(d)
        ov = self._override_for(checked, known_as_of_utc)
        if not self.is_trading_day(checked, known_as_of_utc=known_as_of_utc):
            return ()
        windows = (
            ov.special_sessions
            if (ov is not None and ov.special_sessions)
            else self.regular_sessions
        )
        tz = ZoneInfo(self.timezone_name)
        out: list[tuple[TradingSessionStatus, datetime, datetime]] = []
        for win in windows:
            start_dt = datetime.combine(checked, win.start_local_time, tzinfo=tz).astimezone(UTC)
            end_dt = datetime.combine(checked, win.end_local_time, tzinfo=tz).astimezone(UTC)
            out.append((win.session_status, start_dt, end_dt))
        return tuple(out)

    def local_date(self, ts_utc: datetime) -> date:
        """Convert timezone-aware timestamp into exchange-local calendar date."""
        utc_ts = validate_bounded_utc_timestamp(ts_utc, "ts_utc")
        return utc_ts.astimezone(ZoneInfo(self.timezone_name)).date()

    def session_status_at(
        self, ts_utc: datetime, *, known_as_of_utc: datetime | None = None
    ) -> TradingSessionStatus:
        """Classify a UTC timestamp into `PRE_MARKET`, `REGULAR`, `POST_MARKET`, or `CLOSED`."""
        utc_ts = validate_bounded_utc_timestamp(ts_utc, "ts_utc")
        d = utc_ts.astimezone(ZoneInfo(self.timezone_name)).date()
        bounds = self.session_bounds_utc(d, known_as_of_utc=known_as_of_utc)
        for status, start_utc, end_utc in bounds:
            if start_utc <= utc_ts <= end_utc:
                return status
        return TradingSessionStatus.CLOSED

    def previous_trading_day(self, d: date, *, known_as_of_utc: datetime | None = None) -> date:
        """Step strictly backward to the nearest prior trading day within calendar bounds."""
        cur = self._check_date_in_range(d) - timedelta(days=1)
        while cur >= self.valid_from_date:
            if self.is_trading_day(cur, known_as_of_utc=known_as_of_utc):
                return cur
            cur -= timedelta(days=1)
        raise HistoricalValidationError(
            f"No prior trading day found before {d.isoformat()} inside calendar range."
        )

    def next_trading_day(self, d: date, *, known_as_of_utc: datetime | None = None) -> date:
        """Step strictly forward to the nearest subsequent trading day within calendar bounds."""
        cur = self._check_date_in_range(d) + timedelta(days=1)
        while cur <= self.valid_to_date:
            if self.is_trading_day(cur, known_as_of_utc=known_as_of_utc):
                return cur
            cur += timedelta(days=1)
        raise HistoricalValidationError(
            f"No subsequent trading day found after {d.isoformat()} inside calendar range."
        )

    def resolve_rule(
        self, cadence: ExpiryCadence, reference_date: date
    ) -> ExpiryScheduleRule | None:
        """Locate the effective-dated `ExpiryScheduleRule` matching `(cadence, reference_date)`."""
        checked = self._check_date_in_range(reference_date)
        for rule in self.expiry_rules:
            if rule.expiry_cadence != cadence:
                continue
            if checked >= rule.effective_from_date and (
                rule.effective_to_date is None or checked <= rule.effective_to_date
            ):
                return rule
        return None

    def resolve_expiry_date(
        self,
        nominal_expiry_date: date,
        *,
        holiday_shift: Literal["PREVIOUS_TRADING_DAY", "NEXT_TRADING_DAY"] = "PREVIOUS_TRADING_DAY",
        known_as_of_utc: datetime | None = None,
    ) -> date:
        """Shift a nominal expiry off holidays/weekends cleanly without inventing rules."""
        cur = self._check_date_in_range(nominal_expiry_date)
        if self.is_trading_day(cur, known_as_of_utc=known_as_of_utc):
            return cur
        if holiday_shift == "PREVIOUS_TRADING_DAY":
            return self.previous_trading_day(cur, known_as_of_utc=known_as_of_utc)
        return self.next_trading_day(cur, known_as_of_utc=known_as_of_utc)

    def monthly_expiry_for_month(
        self,
        year: int,
        month: int,
        *,
        known_as_of_utc: datetime | None = None,
    ) -> date:
        """Compute monthly expiry date for `(year, month)` from effective-dated MONTHLY rule."""
        y = validate_strict_int(year, "year", minimum=1970, maximum=2100)
        m = validate_strict_int(month, "month", minimum=1, maximum=12)
        last_day = date(y, m, monthrange(y, m)[1])
        rule = self.resolve_rule(ExpiryCadence.MONTHLY, last_day)
        if rule is None:
            raise HistoricalValidationError(
                f"No effective MONTHLY ExpiryScheduleRule configured for {y:04d}-{m:02d}."
            )
        delta = (last_day.weekday() - rule.target_weekday) % 7
        nominal = last_day - timedelta(days=delta)
        return self.resolve_expiry_date(
            nominal,
            holiday_shift=rule.holiday_shift,
            known_as_of_utc=known_as_of_utc,
        )

    def weekly_expiry_for_date(
        self,
        reference_date: date,
        *,
        known_as_of_utc: datetime | None = None,
    ) -> date:
        """Compute effective-dated weekly expiry for the week containing `reference_date`."""
        checked = self._check_date_in_range(reference_date)
        rule = self.resolve_rule(ExpiryCadence.WEEKLY, checked)
        if rule is None:
            raise HistoricalValidationError(
                f"No effective WEEKLY ExpiryScheduleRule configured for {checked.isoformat()}."
            )
        # Anchor Monday-Sunday week containing reference_date
        week_start = checked - timedelta(days=checked.weekday())
        nominal = week_start + timedelta(days=rule.target_weekday)
        return self.resolve_expiry_date(
            nominal,
            holiday_shift=rule.holiday_shift,
            known_as_of_utc=known_as_of_utc,
        )


def build_nse_default_session_calendar(
    *,
    calendar_id: str = "NSE_FO_CONFIGURED",
    holidays: Sequence[CalendarDayOverride] = (),
    expiry_rules: Sequence[ExpiryScheduleRule] = (),
    valid_from_date: date = _DEFAULT_NSE_MIN_DATE,
    valid_to_date: date = _DEFAULT_NSE_MAX_DATE,
    is_authoritative_exchange_calendar: bool = False,
) -> HistoricalExchangeCalendar:
    """Build an Asia/Kolkata NSE derivatives session calendar from supplied holiday overrides.

    Marks `is_authoritative_exchange_calendar=False` by default because OptionsLab does
    not fabricate a hardcoded multi-decade official NSE holiday table.
    """
    return HistoricalExchangeCalendar(
        calendar_id=calendar_id,
        exchange="NSE",
        timezone_name="Asia/Kolkata",
        is_authoritative_exchange_calendar=is_authoritative_exchange_calendar,
        regular_sessions=(
            ExchangeSessionWindow(
                session_status=TradingSessionStatus.PRE_MARKET,
                start_local_time=time(9, 0, 0),
                end_local_time=time(9, 8, 0),
            ),
            ExchangeSessionWindow(
                session_status=TradingSessionStatus.REGULAR,
                start_local_time=time(9, 15, 0),
                end_local_time=time(15, 30, 0),
            ),
        ),
        weekend_weekdays=(5, 6),
        day_overrides=tuple(holidays),
        expiry_rules=tuple(expiry_rules),
        valid_from_date=valid_from_date,
        valid_to_date=valid_to_date,
    )

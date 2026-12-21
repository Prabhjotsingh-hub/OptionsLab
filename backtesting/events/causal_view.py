"""Read-only CausalDataView preventing look-ahead leakage at the repository query boundary."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

from pydantic import ValidationError

from backtesting.events._common import (
    MAX_CAUSAL_QUERY_LIMIT,
    MAX_LOOKBACK_WINDOW_SECONDS,
    validate_backtest_id,
    validate_backtest_int,
    validate_backtest_optional_id,
    validate_backtest_utc,
)
from backtesting.events.clock import SimulationClock
from backtesting.events.exceptions import BacktestValidationError, CausalLeakageError
from core.enums import BarInterval
from core.validators import validate_strict_date
from market_data.historical import (
    DataOrigin,
    HistoricalDataGrade,
    HistoricalInstrumentVersion,
    HistoricalOptionChainSnapshot,
    HistoricalOptionContract,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalQueryFilter,
    HistoricalRepository,
    HistoricalUnderlyingObservation,
    HistoricalValidationError,
)

__all__ = ["CausalDataView"]


class CausalDataView:
    """Strict causal read proxy bound dynamically to `SimulationClock`.

    Every query binds `clock_utc = current_clock_utc` (or explicit `as_of_utc <= current_clock_utc`)
    directly inside `HistoricalQueryFilter` at the repository boundary so future observations
    or not-yet-effective / not-yet-available metadata cannot leave the store.

    Important threat-model boundary: `CausalDataView` enforces causality strictly relative to
    recorded `available_at_utc`, `[effective_from_utc, effective_to_utc)`, and `listed_at_utc`
    metadata; it cannot detect mislabeled upstream timestamps whose recorded `available_at_utc`
    precedes actual historical public dissemination.
    """

    def __init__(self, repository: HistoricalRepository, clock: SimulationClock) -> None:
        if not isinstance(repository, HistoricalRepository):
            raise BacktestValidationError(
                "CausalDataView requires a valid HistoricalRepository implementation."
            )
        if not isinstance(clock, SimulationClock):
            raise BacktestValidationError("CausalDataView requires a valid SimulationClock.")
        self._repository = repository
        self._clock = clock

    @property
    def current_clock_utc(self) -> datetime:
        """Return current simulation clock UTC timestamp governing causal visibility."""
        return self._clock.current_utc

    def _resolve_causal_window(
        self,
        *,
        start_utc: datetime | None,
        end_utc: datetime | None,
        lookback_seconds: int | None,
        as_of_utc: datetime | None,
        limit: int,
    ) -> tuple[datetime, datetime | None, datetime | None, int]:
        sim_clock = self._clock.current_utc
        effective_clock = sim_clock
        if as_of_utc is not None:
            requested_as_of = validate_backtest_utc(as_of_utc, "as_of_utc")
            if requested_as_of > sim_clock:
                raise CausalLeakageError(
                    f"Causal query as_of_utc ({requested_as_of.isoformat()}) cannot exceed "
                    f"simulation clock ({sim_clock.isoformat()})."
                )
            effective_clock = requested_as_of

        if start_utc is not None and lookback_seconds is not None:
            raise BacktestValidationError(
                "Specify at most one of start_utc or lookback_seconds, not both."
            )

        resolved_start: datetime | None = None
        if lookback_seconds is not None:
            lb_secs = validate_backtest_int(
                lookback_seconds,
                "lookback_seconds",
                minimum=0,
                maximum=MAX_LOOKBACK_WINDOW_SECONDS,
            )
            resolved_start = max(
                datetime(1970, 1, 1, tzinfo=UTC),
                effective_clock - timedelta(seconds=lb_secs),
            )
        elif start_utc is not None:
            resolved_start = validate_backtest_utc(start_utc, "start_utc")
            if resolved_start > effective_clock:
                raise CausalLeakageError(
                    f"Causal query start_utc ({resolved_start.isoformat()}) cannot exceed "
                    f"clock ({effective_clock.isoformat()})."
                )

        resolved_end: datetime | None = None
        if end_utc is not None:
            resolved_end = validate_backtest_utc(end_utc, "end_utc")
            if resolved_end > effective_clock:
                raise CausalLeakageError(
                    f"Causal query end_utc ({resolved_end.isoformat()}) cannot exceed "
                    f"clock ({effective_clock.isoformat()})."
                )

        if (
            resolved_start is not None
            and resolved_end is not None
            and resolved_end < resolved_start
        ):
            raise BacktestValidationError("end_utc cannot precede start_utc.")

        clean_limit = validate_backtest_int(
            limit, "limit", minimum=1, maximum=MAX_CAUSAL_QUERY_LIMIT
        )
        return effective_clock, resolved_start, resolved_end, clean_limit

    @staticmethod
    def _validate_opt_exp(expiration_date: date | None) -> date | None:
        if expiration_date is None:
            return None
        try:
            return validate_strict_date(expiration_date, "expiration_date")
        except Exception as exc:
            raise BacktestValidationError(str(exc)) from exc

    @staticmethod
    def _build_query_filter(
        *,
        canonical_instrument_id: str | None = None,
        underlying_id: str | None = None,
        expiration_date: date | None = None,
        interval: BarInterval | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        clock_utc: datetime,
        sources: Sequence[str] | None = None,
        data_origins: Sequence[DataOrigin] | None = None,
        grades: Sequence[HistoricalDataGrade] | None = None,
        min_grade: HistoricalDataGrade | None = None,
        limit: int = 1_000,
    ) -> HistoricalQueryFilter:
        if sources is not None and (isinstance(sources, (str, bytes)) or len(sources) == 0):
            raise BacktestValidationError("sources must be a non-empty sequence of strings.")
        if data_origins is not None and len(data_origins) == 0:
            raise BacktestValidationError("data_origins cannot be empty when specified.")
        if grades is not None and len(grades) == 0:
            raise BacktestValidationError("grades cannot be empty when specified.")
        try:
            return HistoricalQueryFilter(
                canonical_instrument_id=canonical_instrument_id,
                underlying_id=underlying_id,
                expiration_date=expiration_date,
                interval=interval,
                start_utc=start_utc,
                end_utc=end_utc,
                clock_utc=clock_utc,
                sources=tuple(sources) if sources is not None else None,
                data_origins=tuple(data_origins) if data_origins is not None else None,
                grades=tuple(grades) if grades is not None else None,
                min_grade=min_grade,
                limit=limit,
            )
        except (HistoricalValidationError, ValidationError) as exc:
            raise BacktestValidationError(str(exc)) from exc

    def get_option_quotes(
        self,
        *,
        canonical_instrument_id: str | None = None,
        underlying_id: str | None = None,
        expiration_date: date | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        lookback_seconds: int | None = None,
        as_of_utc: datetime | None = None,
        sources: Sequence[str] | None = None,
        data_origins: Sequence[DataOrigin] | None = None,
        grades: Sequence[HistoricalDataGrade] | None = None,
        min_grade: HistoricalDataGrade | None = None,
        limit: int = 1_000,
    ) -> tuple[HistoricalOptionQuote, ...]:
        """Query option quotes strictly obeying `available_at_utc <= clock_utc`."""
        eff_clock, eff_start, eff_end, clean_limit = self._resolve_causal_window(
            start_utc=start_utc,
            end_utc=end_utc,
            lookback_seconds=lookback_seconds,
            as_of_utc=as_of_utc,
            limit=limit,
        )
        flt = self._build_query_filter(
            canonical_instrument_id=validate_backtest_optional_id(
                canonical_instrument_id, "canonical_instrument_id"
            ),
            underlying_id=validate_backtest_optional_id(underlying_id, "underlying_id"),
            expiration_date=self._validate_opt_exp(expiration_date),
            start_utc=eff_start,
            end_utc=eff_end,
            clock_utc=eff_clock,
            sources=sources,
            data_origins=data_origins,
            grades=grades,
            min_grade=min_grade,
            limit=clean_limit,
        )
        records = self._repository.query_option_quotes(flt)
        for rec in records:
            if rec.available_at_utc > eff_clock:
                raise CausalLeakageError(
                    f"Repository violated causal boundary on option quote for "
                    f"'{rec.canonical_instrument_id}'."
                )
        return records

    def get_price_bars(
        self,
        *,
        canonical_instrument_id: str | None = None,
        interval: BarInterval | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        lookback_seconds: int | None = None,
        as_of_utc: datetime | None = None,
        sources: Sequence[str] | None = None,
        data_origins: Sequence[DataOrigin] | None = None,
        grades: Sequence[HistoricalDataGrade] | None = None,
        min_grade: HistoricalDataGrade | None = None,
        limit: int = 1_000,
    ) -> tuple[HistoricalPriceBar, ...]:
        """Query historical price bars strictly obeying `available_at_utc <= clock_utc`."""
        eff_clock, eff_start, eff_end, clean_limit = self._resolve_causal_window(
            start_utc=start_utc,
            end_utc=end_utc,
            lookback_seconds=lookback_seconds,
            as_of_utc=as_of_utc,
            limit=limit,
        )
        flt = self._build_query_filter(
            canonical_instrument_id=validate_backtest_optional_id(
                canonical_instrument_id, "canonical_instrument_id"
            ),
            interval=interval,
            start_utc=eff_start,
            end_utc=eff_end,
            clock_utc=eff_clock,
            sources=sources,
            data_origins=data_origins,
            grades=grades,
            min_grade=min_grade,
            limit=clean_limit,
        )
        bars = self._repository.query_price_bars(flt)
        for bar in bars:
            if bar.available_at_utc > eff_clock:
                raise CausalLeakageError(
                    f"Repository violated causal boundary on price bar for "
                    f"'{bar.canonical_instrument_id}'."
                )
        return bars

    def get_underlying_observations(
        self,
        *,
        underlying_id: str | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        lookback_seconds: int | None = None,
        as_of_utc: datetime | None = None,
        sources: Sequence[str] | None = None,
        data_origins: Sequence[DataOrigin] | None = None,
        limit: int = 1_000,
    ) -> tuple[HistoricalUnderlyingObservation, ...]:
        """Query underlying spot observations strictly obeying `available_at_utc <= clock_utc`."""
        eff_clock, eff_start, eff_end, clean_limit = self._resolve_causal_window(
            start_utc=start_utc,
            end_utc=end_utc,
            lookback_seconds=lookback_seconds,
            as_of_utc=as_of_utc,
            limit=limit,
        )
        flt = self._build_query_filter(
            underlying_id=validate_backtest_optional_id(underlying_id, "underlying_id"),
            start_utc=eff_start,
            end_utc=eff_end,
            clock_utc=eff_clock,
            sources=sources,
            data_origins=data_origins,
            limit=clean_limit,
        )
        obs = self._repository.query_underlying_observations(flt)
        for item in obs:
            if item.available_at_utc > eff_clock:
                raise CausalLeakageError(
                    f"Repository violated causal boundary on underlying observation "
                    f"for '{item.underlying_id}'."
                )
        return obs

    def get_option_chain_snapshot(
        self,
        snapshot_id: str,
        *,
        as_of_utc: datetime | None = None,
    ) -> HistoricalOptionChainSnapshot | None:
        """Retrieve snapshot by ID strictly iff causally available at current clock."""
        clean_id = validate_backtest_id(snapshot_id, "snapshot_id")
        eff_clock, _, _, _ = self._resolve_causal_window(
            start_utc=None,
            end_utc=None,
            lookback_seconds=None,
            as_of_utc=as_of_utc,
            limit=1,
        )
        snap = self._repository.get_option_chain_snapshot(clean_id, clock_utc=eff_clock)
        if snap is None:
            return None
        if not snap.is_visible_at(eff_clock) or len(snap.visible_quotes_at(eff_clock)) != len(
            snap.quotes
        ):
            raise CausalLeakageError(
                f"Repository violated causal boundary on option chain snapshot '{clean_id}'."
            )
        return snap

    def get_option_chain_snapshots(
        self,
        *,
        underlying_id: str | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        lookback_seconds: int | None = None,
        as_of_utc: datetime | None = None,
        sources: Sequence[str] | None = None,
        limit: int = 1_000,
    ) -> tuple[HistoricalOptionChainSnapshot, ...]:
        """Query option-chain snapshots strictly obeying `available_at_utc <= clock_utc`."""
        eff_clock, eff_start, eff_end, clean_limit = self._resolve_causal_window(
            start_utc=start_utc,
            end_utc=end_utc,
            lookback_seconds=lookback_seconds,
            as_of_utc=as_of_utc,
            limit=limit,
        )
        flt = self._build_query_filter(
            underlying_id=validate_backtest_optional_id(underlying_id, "underlying_id"),
            start_utc=eff_start,
            end_utc=eff_end,
            clock_utc=eff_clock,
            sources=sources,
            limit=clean_limit,
        )
        snaps = self._repository.query_option_chain_snapshots(flt)
        for snap in snaps:
            if not snap.is_visible_at(eff_clock) or len(snap.visible_quotes_at(eff_clock)) != len(
                snap.quotes
            ):
                raise CausalLeakageError(
                    f"Repository violated causal boundary on option chain snapshot "
                    f"'{snap.snapshot_id}'."
                )
        return snaps

    def get_instrument_versions(
        self,
        *,
        canonical_instrument_id: str | None = None,
        underlying_id: str | None = None,
        as_of_utc: datetime | None = None,
        sources: Sequence[str] | None = None,
        limit: int = 1_000,
    ) -> tuple[HistoricalInstrumentVersion, ...]:
        """Query point-in-time instrument versions obeying effective AND availability bounds."""
        eff_clock, _, _, clean_limit = self._resolve_causal_window(
            start_utc=None,
            end_utc=None,
            lookback_seconds=None,
            as_of_utc=as_of_utc,
            limit=limit,
        )
        flt = self._build_query_filter(
            canonical_instrument_id=validate_backtest_optional_id(
                canonical_instrument_id, "canonical_instrument_id"
            ),
            underlying_id=validate_backtest_optional_id(underlying_id, "underlying_id"),
            clock_utc=eff_clock,
            sources=sources,
            limit=clean_limit,
        )
        versions = self._repository.query_instrument_versions(flt)
        for ver in versions:
            if not ver.is_visible_at(eff_clock):
                raise CausalLeakageError(
                    f"Repository violated metadata visibility boundary on instrument "
                    f"'{ver.canonical_instrument_id}'."
                )
        return versions

    def get_option_contracts(
        self,
        *,
        canonical_instrument_id: str | None = None,
        underlying_id: str | None = None,
        expiration_date: date | None = None,
        as_of_utc: datetime | None = None,
        sources: Sequence[str] | None = None,
        limit: int = 1_000,
    ) -> tuple[HistoricalOptionContract, ...]:
        """Query point-in-time option contracts obeying effective, listed & availability bounds."""
        eff_clock, _, _, clean_limit = self._resolve_causal_window(
            start_utc=None,
            end_utc=None,
            lookback_seconds=None,
            as_of_utc=as_of_utc,
            limit=limit,
        )
        flt = self._build_query_filter(
            canonical_instrument_id=validate_backtest_optional_id(
                canonical_instrument_id, "canonical_instrument_id"
            ),
            underlying_id=validate_backtest_optional_id(underlying_id, "underlying_id"),
            expiration_date=self._validate_opt_exp(expiration_date),
            clock_utc=eff_clock,
            sources=sources,
            limit=clean_limit,
        )
        contracts = self._repository.query_option_contracts(flt)
        for con in contracts:
            if not con.is_visible_at(eff_clock):
                raise CausalLeakageError(
                    f"Repository violated metadata visibility boundary on option contract "
                    f"'{con.canonical_contract_id}'."
                )
        return contracts

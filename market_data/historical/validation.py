"""Deterministic validation, causality checking, duplicate detection, and grading logic."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from decimal import Decimal

from pydantic import ValidationError

from core.enums import DataQualityStatus, TradingSessionStatus
from market_data.historical._common import (
    MAX_BATCH_OBSERVATIONS,
    MAX_VERSION_CHAIN_LENGTH,
    isolated_historical_decimal_context,
    validate_bounded_non_negative_decimal,
    validate_bounded_strict_decimal,
    validate_bounded_utc_timestamp,
    validate_sequence_input,
)
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    CorporateActionType,
    DataOrigin,
    HistoricalDataGrade,
    HistoricalValidationCode,
    ValidationSeverity,
)
from market_data.historical.exceptions import (
    HistoricalCausalityError,
    HistoricalValidationError,
)
from market_data.historical.instruments import (
    CorporateActionRecord,
    HistoricalInstrumentVersion,
)
from market_data.historical.quality import (
    _NON_SILVER_ORIGINS,
    BatchValidationReport,
    HistoricalQualityAssessment,
    HistoricalValidationFinding,
    QualityPolicyConfig,
)
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    _validate_data_origin,
)
from market_data.instruments import InstrumentStatus

__all__ = [
    "assert_causally_visible",
    "assess_option_quote_quality",
    "assess_price_bar_quality",
    "detect_duplicate_quotes",
    "is_causally_visible",
    "validate_instrument_lifecycle_chain",
    "validate_option_quote_batch",
    "validate_raw_quote_payload",
]

_ZERO = Decimal("0")


def is_causally_visible(available_at_utc: datetime, clock_utc: datetime) -> bool:
    """Return True iff `available_at_utc <= clock_utc` using strict UTC validation."""
    avail = validate_bounded_utc_timestamp(available_at_utc, "available_at_utc")
    clock = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
    return avail <= clock


def assert_causally_visible(
    available_at_utc: datetime,
    clock_utc: datetime,
    *,
    item_label: str = "observation",
) -> None:
    """Raise HistoricalCausalityError if `available_at_utc > clock_utc`."""
    avail = validate_bounded_utc_timestamp(available_at_utc, "available_at_utc")
    clock = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
    if avail > clock:
        raise HistoricalCausalityError(
            f"Causal lookahead violation on {item_label}: available_at_utc "
            f"({avail.isoformat()}) > clock_utc ({clock.isoformat()})."
        )


def _add_finding(
    findings: list[HistoricalValidationFinding],
    *,
    code: HistoricalValidationCode,
    severity: ValidationSeverity,
    message: str,
    field_name: str | None = None,
    instrument_id: str | None = None,
    obs_ts: datetime | None = None,
) -> None:
    findings.append(
        HistoricalValidationFinding(
            code=code,
            severity=severity,
            message=message,
            field_name=field_name,
            instrument_id=instrument_id,
            observation_timestamp_utc=obs_ts,
        )
    )


def _build_assessment_from_findings(
    *,
    data_origin: DataOrigin,
    findings: list[HistoricalValidationFinding],
    is_two_sided: bool,
    has_sizes: bool,
    is_stale_or_partial: bool,
    has_settlement_or_closing: bool,
    is_non_regular_session: bool,
    clock_utc: datetime | None,
) -> HistoricalQualityAssessment:
    has_error = any(f.severity == ValidationSeverity.ERROR for f in findings)
    if has_error:
        return HistoricalQualityAssessment(
            grade=HistoricalDataGrade.REJECTED,
            data_origin=data_origin,
            findings=tuple(findings),
            is_accepted_for_execution=False,
            is_accepted_for_mark=False,
            is_rejected=True,
            assessed_at_utc=clock_utc,
        )

    if data_origin in _NON_SILVER_ORIGINS:
        grade = HistoricalDataGrade.BRONZE
        exec_ok = False
        mark_ok = True
    elif (
        data_origin == DataOrigin.OBSERVED
        and is_two_sided
        and has_sizes
        and not is_stale_or_partial
        and not is_non_regular_session
    ):
        grade = HistoricalDataGrade.GOLD
        exec_ok = True
        mark_ok = True
    elif data_origin in (
        DataOrigin.OBSERVED,
        DataOrigin.EXCHANGE_SETTLEMENT,
        DataOrigin.CORPORATE_ACTION_ADJUSTED,
    ) and (is_two_sided or has_settlement_or_closing):
        grade = HistoricalDataGrade.SILVER
        exec_ok = is_two_sided and not is_non_regular_session
        mark_ok = True
    else:
        grade = HistoricalDataGrade.BRONZE
        exec_ok = False
        mark_ok = True

    return HistoricalQualityAssessment(
        grade=grade,
        data_origin=data_origin,
        findings=tuple(findings),
        is_accepted_for_execution=exec_ok,
        is_accepted_for_mark=mark_ok,
        is_rejected=False,
        assessed_at_utc=clock_utc,
    )


def _check_tick_alignment(
    quote: HistoricalOptionQuote,
    tick_size: Decimal,
    findings: list[HistoricalValidationFinding],
    *,
    strict_error: bool,
) -> None:
    sev = ValidationSeverity.ERROR if strict_error else ValidationSeverity.WARNING
    with isolated_historical_decimal_context():
        for fname, val in (
            ("bid", quote.bid),
            ("ask", quote.ask),
            ("last_price", quote.last_price),
        ):
            if val is not None and val > _ZERO and (val % tick_size) != _ZERO:
                _add_finding(
                    findings,
                    code=HistoricalValidationCode.TICK_SIZE_VIOLATION,
                    severity=sev,
                    message=(
                        f"{fname} ({val}) is not an integer multiple of tick_size ({tick_size})."
                    ),
                    field_name=fname,
                    instrument_id=quote.canonical_instrument_id,
                    obs_ts=quote.observation_timestamp_utc,
                )


def assess_option_quote_quality(
    quote: HistoricalOptionQuote,
    *,
    contract: HistoricalOptionContract | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
    clock_utc: datetime | None = None,
    policy: QualityPolicyConfig | None = None,
) -> HistoricalQualityAssessment:
    """Grade and explain a validated `HistoricalOptionQuote` against contract, calendar & clock."""
    if not isinstance(quote, HistoricalOptionQuote):
        raise HistoricalValidationError("quote must be a HistoricalOptionQuote instance.")
    cfg = policy if policy is not None else QualityPolicyConfig()
    eff_clock = (
        validate_bounded_utc_timestamp(clock_utc, "clock_utc") if clock_utc is not None else None
    )
    findings: list[HistoricalValidationFinding] = []
    inst_id = quote.canonical_instrument_id
    obs_ts = quote.observation_timestamp_utc
    origin = quote.provenance.data_origin

    if eff_clock is not None and quote.available_at_utc > eff_clock:
        _add_finding(
            findings,
            code=HistoricalValidationCode.FUTURE_AVAILABILITY_LEAK,
            severity=ValidationSeverity.ERROR,
            message=(
                f"Observation available_at_utc ({quote.available_at_utc.isoformat()}) "
                f"exceeds clock_utc ({eff_clock.isoformat()})."
            ),
            field_name="available_at_utc",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )

    if quote.quality_status == DataQualityStatus.SUSPECT:
        _add_finding(
            findings,
            code=HistoricalValidationCode.SUSPECT_QUALITY_STATUS,
            severity=ValidationSeverity.ERROR,
            message="Quote marked with SUSPECT quality status.",
            field_name="quality_status",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )

    if cfg.reject_zero_price_options:
        for fname, val in (
            ("ask", quote.ask),
            ("last_price", quote.last_price),
        ):
            if val is not None and val <= _ZERO:
                _add_finding(
                    findings,
                    code=HistoricalValidationCode.NON_POSITIVE_PRICE,
                    severity=ValidationSeverity.ERROR,
                    message=f"Option {fname} price cannot be zero under positive-option policy.",
                    field_name=fname,
                    instrument_id=inst_id,
                    obs_ts=obs_ts,
                )

    if contract is not None:
        if contract.canonical_contract_id != quote.canonical_instrument_id:
            _add_finding(
                findings,
                code=HistoricalValidationCode.INSTRUMENT_MISMATCH,
                severity=ValidationSeverity.ERROR,
                message=(
                    f"Quote instrument '{quote.canonical_instrument_id}' mismatches "
                    f"contract '{contract.canonical_contract_id}'."
                ),
                field_name="canonical_instrument_id",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
        if contract.currency != quote.currency:
            _add_finding(
                findings,
                code=HistoricalValidationCode.CURRENCY_MISMATCH,
                severity=ValidationSeverity.ERROR,
                message=(
                    f"Quote currency '{quote.currency}' mismatches contract currency "
                    f"'{contract.currency}'."
                ),
                field_name="currency",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
        if obs_ts < contract.instrument.effective_from_utc:
            _add_finding(
                findings,
                code=HistoricalValidationCode.PRE_EFFECTIVE_OBSERVATION,
                severity=ValidationSeverity.ERROR,
                message="Observation precedes contract instrument effective_from_utc.",
                field_name="observation_timestamp_utc",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
        if (
            contract.instrument.effective_to_utc is not None
            and obs_ts >= contract.instrument.effective_to_utc
        ):
            _add_finding(
                findings,
                code=HistoricalValidationCode.POST_EFFECTIVE_OBSERVATION,
                severity=ValidationSeverity.ERROR,
                message="Observation falls outside contract version effective_to_utc.",
                field_name="observation_timestamp_utc",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
        if contract.instrument.status in (InstrumentStatus.SUSPENDED, InstrumentStatus.INACTIVE):
            _add_finding(
                findings,
                code=HistoricalValidationCode.SUSPENDED_OR_INACTIVE_INSTRUMENT,
                severity=ValidationSeverity.ERROR,
                message=f"Contract instrument version is {contract.instrument.status.value}.",
                field_name="instrument.status",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
        if cfg.reject_expired_contract_quotes:
            local_d = calendar.local_date(obs_ts) if calendar is not None else obs_ts.date()
            if contract.is_expired_on(local_d):
                _add_finding(
                    findings,
                    code=HistoricalValidationCode.POST_EXPIRY_OBSERVATION,
                    severity=ValidationSeverity.ERROR,
                    message=(
                        f"Observation date {local_d.isoformat()} follows contract "
                        f"expiration_date {contract.expiration_date.isoformat()}."
                    ),
                    field_name="observation_timestamp_utc",
                    instrument_id=inst_id,
                    obs_ts=obs_ts,
                )
        if contract.instrument.tick_size is not None:
            _check_tick_alignment(
                quote,
                contract.instrument.tick_size,
                findings,
                strict_error=cfg.enforce_tick_size_alignment,
            )

    if calendar is not None:
        if not calendar.is_authoritative_exchange_calendar:
            _add_finding(
                findings,
                code=HistoricalValidationCode.PROVISIONAL_EXCHANGE_CALENDAR,
                severity=ValidationSeverity.INFO,
                message="Validated against configured (non-authoritative) exchange calendar.",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
        local_d = calendar.local_date(obs_ts)
        if not calendar.is_trading_day(local_d, known_as_of_utc=eff_clock):
            _add_finding(
                findings,
                code=HistoricalValidationCode.NON_TRADING_CALENDAR_DAY,
                severity=ValidationSeverity.ERROR,
                message=(
                    f"Date {local_d.isoformat()} is not a trading day on calendar "
                    f"'{calendar.calendar_id}'."
                ),
                field_name="observation_timestamp_utc",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
        elif (
            cfg.require_regular_session_for_execution
            and calendar.session_status_at(obs_ts, known_as_of_utc=eff_clock)
            != TradingSessionStatus.REGULAR
        ):
            _add_finding(
                findings,
                code=HistoricalValidationCode.NON_TRADING_SESSION_STATUS,
                severity=ValidationSeverity.WARNING,
                message="Quote timestamp lies outside regular trading session hours.",
                field_name="observation_timestamp_utc",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )

    # Quality degradation / provenance checks
    is_stale_or_partial = False
    if origin in _NON_SILVER_ORIGINS:
        _add_finding(
            findings,
            code=HistoricalValidationCode.SYNTHETIC_OR_ESTIMATED_DATA,
            severity=ValidationSeverity.WARNING,
            message=f"DataOrigin '{origin.value}' is non-observed; execution grade disallowed.",
            field_name="provenance.data_origin",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )
    elif origin != DataOrigin.OBSERVED:
        _add_finding(
            findings,
            code=HistoricalValidationCode.NON_OBSERVED_DATA_ORIGIN,
            severity=ValidationSeverity.WARNING,
            message=f"DataOrigin '{origin.value}' caps maximum quality grade at SILVER.",
            field_name="provenance.data_origin",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )

    if quote.bid is not None and quote.ask is not None:
        if quote.bid == quote.ask:
            _add_finding(
                findings,
                code=HistoricalValidationCode.LOCKED_MARKET,
                severity=(
                    ValidationSeverity.WARNING
                    if cfg.locked_market_is_warning
                    else ValidationSeverity.ERROR
                ),
                message=f"Locked quote detected: bid == ask == {quote.bid}.",
                field_name="bid",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
        if not quote.has_executable_sizes:
            _add_finding(
                findings,
                code=HistoricalValidationCode.MISSING_QUOTE_SIZES,
                severity=ValidationSeverity.WARNING,
                message="Two-sided quote lacks positive bid_size and ask_size.",
                field_name="bid_size",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
    elif quote.bid is not None or quote.ask is not None:
        _add_finding(
            findings,
            code=HistoricalValidationCode.ONE_SIDED_QUOTE,
            severity=ValidationSeverity.WARNING,
            message="One-sided quote only (missing bid or ask); unsafe for unconstrained fill.",
            field_name="bid" if quote.bid is None else "ask",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )
    else:
        _add_finding(
            findings,
            code=HistoricalValidationCode.MISSING_BID_ASK_SPREAD,
            severity=ValidationSeverity.WARNING,
            message="Missing two-sided bid/ask spread.",
            field_name="bid",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )
        if quote.last_price is not None and quote.closing_settlement_price is None:
            _add_finding(
                findings,
                code=HistoricalValidationCode.LTP_WITHOUT_TWO_SIDED_QUOTE,
                severity=ValidationSeverity.WARNING,
                message="LTP only without bid/ask or settlement price; capped at BRONZE.",
                field_name="last_price",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )

    if quote.quality_status == DataQualityStatus.STALE:
        is_stale_or_partial = True
        _add_finding(
            findings,
            code=HistoricalValidationCode.STALE_OBSERVATION,
            severity=ValidationSeverity.WARNING,
            message="Quote carries STALE status.",
            field_name="quality_status",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )
    elif quote.quality_status in (DataQualityStatus.PARTIAL, DataQualityStatus.INDICATIVE):
        is_stale_or_partial = True
        _add_finding(
            findings,
            code=HistoricalValidationCode.PARTIAL_OR_INDICATIVE_STATUS,
            severity=ValidationSeverity.WARNING,
            message=f"Quote carries {quote.quality_status.value} quality status.",
            field_name="quality_status",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )

    if eff_clock is not None:
        age = eff_clock - quote.quote_timestamp_utc
        if age > timedelta(seconds=cfg.max_staleness_seconds):
            is_stale_or_partial = True
            _add_finding(
                findings,
                code=HistoricalValidationCode.STALE_OBSERVATION,
                severity=ValidationSeverity.WARNING,
                message=(
                    f"Quote age ({age}) exceeds max_staleness_seconds "
                    f"({cfg.max_staleness_seconds}s)."
                ),
                field_name="quote_timestamp_utc",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )

    if quote.underlying_timestamp_utc is not None:
        lag = abs(quote.quote_timestamp_utc - quote.underlying_timestamp_utc)
        if lag > timedelta(seconds=cfg.max_spot_async_lag_seconds):
            is_stale_or_partial = True
            _add_finding(
                findings,
                code=HistoricalValidationCode.ASYNCHRONOUS_SPOT_LAG,
                severity=ValidationSeverity.WARNING,
                message=(
                    f"Spot vs option quote skew ({lag}) exceeds {cfg.max_spot_async_lag_seconds}s."
                ),
                field_name="underlying_timestamp_utc",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )

    if quote.volume is not None and quote.volume == _ZERO:
        _add_finding(
            findings,
            code=HistoricalValidationCode.ZERO_VOLUME,
            severity=ValidationSeverity.INFO,
            message="Zero traded volume reported.",
            field_name="volume",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )

    if quote.observed_implied_volatility is not None:
        _add_finding(
            findings,
            code=HistoricalValidationCode.UNVERIFIED_PROVIDER_ANALYTICS,
            severity=ValidationSeverity.INFO,
            message=(
                "External observed_implied_volatility recorded strictly separately from core IV."
            ),
            field_name="observed_implied_volatility",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )

    non_regular = quote.session_status != TradingSessionStatus.REGULAR
    if non_regular and cfg.require_regular_session_for_execution:
        _add_finding(
            findings,
            code=HistoricalValidationCode.NON_TRADING_SESSION_STATUS,
            severity=ValidationSeverity.WARNING,
            message=f"Session status is '{quote.session_status.value}' rather than REGULAR.",
            field_name="session_status",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )

    return _build_assessment_from_findings(
        data_origin=origin,
        findings=findings,
        is_two_sided=quote.is_two_sided,
        has_sizes=quote.has_executable_sizes,
        is_stale_or_partial=is_stale_or_partial,
        has_settlement_or_closing=quote.closing_settlement_price is not None,
        is_non_regular_session=non_regular,
        clock_utc=eff_clock,
    )


def _extract_raw_origin(payload: Mapping[str, object]) -> DataOrigin:
    prov = payload.get("provenance")
    if isinstance(prov, HistoricalDataProvenance):
        return prov.data_origin
    if isinstance(prov, Mapping):
        raw_orig = prov.get("data_origin")
        if raw_orig is not None:
            try:
                return _validate_data_origin(raw_orig)
            except HistoricalValidationError:
                pass
    raw_top = payload.get("data_origin")
    if raw_top is not None:
        try:
            return _validate_data_origin(raw_top)
        except HistoricalValidationError:
            pass
    return DataOrigin.OBSERVED


def _check_raw_decimal_field(
    payload: Mapping[str, object],
    field_name: str,
    findings: list[HistoricalValidationFinding],
    inst_id: str | None,
    *,
    allow_negative: bool = False,
) -> Decimal | None:
    if field_name not in payload or payload[field_name] is None:
        return None
    raw = payload[field_name]
    try:
        return (
            validate_bounded_strict_decimal(raw, field_name)
            if allow_negative
            else validate_bounded_non_negative_decimal(raw, field_name)
        )
    except HistoricalValidationError as exc:
        msg = str(exc)
        if "NaN" in msg or "Infinity" in msg:
            code = HistoricalValidationCode.NON_FINITE_NUMERIC
        elif "negative" in msg.lower():
            if field_name == "open_interest":
                code = HistoricalValidationCode.NEGATIVE_OPEN_INTEREST
            elif field_name in ("bid_size", "ask_size", "volume"):
                code = HistoricalValidationCode.NEGATIVE_SIZE_OR_VOLUME
            else:
                code = HistoricalValidationCode.NON_POSITIVE_PRICE
        else:
            code = HistoricalValidationCode.INVALID_DECIMAL
        _add_finding(
            findings,
            code=code,
            severity=ValidationSeverity.ERROR,
            message=msg,
            field_name=field_name,
            instrument_id=inst_id,
        )
        return None


def validate_raw_quote_payload(
    payload: Mapping[str, object],
    *,
    contract: HistoricalOptionContract | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
    clock_utc: datetime | None = None,
    policy: QualityPolicyConfig | None = None,
) -> HistoricalQualityAssessment:
    """Validate an unparsed raw option quote dictionary without silently dropping errors.

    Returns an explainable `HistoricalQualityAssessment` (`REJECTED` with machine-readable
    reason codes on crossed markets, non-finite numbers, negative sizes, orphan depth, or
    invalid timestamps) rather than raising or discarding corrupt records.
    """
    if not isinstance(payload, Mapping):
        raise HistoricalValidationError("payload must be a mapping.")
    eff_clock = (
        validate_bounded_utc_timestamp(clock_utc, "clock_utc") if clock_utc is not None else None
    )
    inst_id_raw = payload.get("canonical_instrument_id")
    inst_id = str(inst_id_raw) if isinstance(inst_id_raw, str) and inst_id_raw.strip() else None
    origin = _extract_raw_origin(payload)
    findings: list[HistoricalValidationFinding] = []

    try:
        quote = HistoricalOptionQuote.model_validate(payload)
    except (ValidationError, HistoricalValidationError) as exc:
        # Inspect specific root causes deterministically for transparent diagnostics
        bid = _check_raw_decimal_field(payload, "bid", findings, inst_id)
        ask = _check_raw_decimal_field(payload, "ask", findings, inst_id)
        bid_size = _check_raw_decimal_field(payload, "bid_size", findings, inst_id)
        ask_size = _check_raw_decimal_field(payload, "ask_size", findings, inst_id)
        _check_raw_decimal_field(payload, "last_price", findings, inst_id)
        _check_raw_decimal_field(payload, "closing_settlement_price", findings, inst_id)
        _check_raw_decimal_field(payload, "volume", findings, inst_id)
        _check_raw_decimal_field(payload, "open_interest", findings, inst_id)
        _check_raw_decimal_field(payload, "observed_implied_volatility", findings, inst_id)
        _check_raw_decimal_field(payload, "underlying_spot_price", findings, inst_id)

        if bid is not None and ask is not None and bid > ask:
            _add_finding(
                findings,
                code=HistoricalValidationCode.CROSSED_MARKET,
                severity=ValidationSeverity.ERROR,
                message=f"Crossed market: bid ({bid}) > ask ({ask}).",
                field_name="bid",
                instrument_id=inst_id,
            )
        if bid is None and bid_size is not None:
            _add_finding(
                findings,
                code=HistoricalValidationCode.ORPHAN_QUOTE_SIZE,
                severity=ValidationSeverity.ERROR,
                message="bid_size specified without bid price.",
                field_name="bid_size",
                instrument_id=inst_id,
            )
        if ask is None and ask_size is not None:
            _add_finding(
                findings,
                code=HistoricalValidationCode.ORPHAN_QUOTE_SIZE,
                severity=ValidationSeverity.ERROR,
                message="ask_size specified without ask price.",
                field_name="ask_size",
                instrument_id=inst_id,
            )

        q_ts: datetime | None = None
        o_ts: datetime | None = None
        a_ts: datetime | None = None
        for ts_name in (
            "quote_timestamp_utc",
            "observation_timestamp_utc",
            "available_at_utc",
            "underlying_timestamp_utc",
        ):
            raw_ts = payload.get(ts_name)
            if raw_ts is None:
                if ts_name != "underlying_timestamp_utc":
                    _add_finding(
                        findings,
                        code=HistoricalValidationCode.INVALID_TIMESTAMP,
                        severity=ValidationSeverity.ERROR,
                        message=f"Missing required timestamp '{ts_name}'.",
                        field_name=ts_name,
                        instrument_id=inst_id,
                    )
            else:
                try:
                    parsed_ts = validate_bounded_utc_timestamp(raw_ts, ts_name)
                    if ts_name == "quote_timestamp_utc":
                        q_ts = parsed_ts
                    elif ts_name == "observation_timestamp_utc":
                        o_ts = parsed_ts
                    elif ts_name == "available_at_utc":
                        a_ts = parsed_ts
                except HistoricalValidationError as ts_exc:
                    _add_finding(
                        findings,
                        code=HistoricalValidationCode.INVALID_TIMESTAMP,
                        severity=ValidationSeverity.ERROR,
                        message=str(ts_exc),
                        field_name=ts_name,
                        instrument_id=inst_id,
                    )

        if q_ts is not None and o_ts is not None and q_ts > o_ts:
            _add_finding(
                findings,
                code=HistoricalValidationCode.SUSPICIOUS_TIMESTAMP_ORDER,
                severity=ValidationSeverity.ERROR,
                message="quote_timestamp_utc > observation_timestamp_utc.",
                field_name="quote_timestamp_utc",
                instrument_id=inst_id,
            )
        if o_ts is not None and a_ts is not None and o_ts > a_ts:
            _add_finding(
                findings,
                code=HistoricalValidationCode.FUTURE_AVAILABILITY_LEAK,
                severity=ValidationSeverity.ERROR,
                message="observation_timestamp_utc > available_at_utc.",
                field_name="available_at_utc",
                instrument_id=inst_id,
            )
        if a_ts is not None and eff_clock is not None and a_ts > eff_clock:
            _add_finding(
                findings,
                code=HistoricalValidationCode.FUTURE_AVAILABILITY_LEAK,
                severity=ValidationSeverity.ERROR,
                message="available_at_utc > clock_utc.",
                field_name="available_at_utc",
                instrument_id=inst_id,
            )

        if not findings:
            _add_finding(
                findings,
                code=HistoricalValidationCode.NO_PRICE_PRESENT
                if "price" in str(exc).lower()
                else HistoricalValidationCode.INVALID_DECIMAL,
                severity=ValidationSeverity.ERROR,
                message=str(exc).splitlines()[0][:240],
                instrument_id=inst_id,
            )

        return HistoricalQualityAssessment(
            grade=HistoricalDataGrade.REJECTED,
            data_origin=origin,
            findings=tuple(findings),
            is_accepted_for_execution=False,
            is_accepted_for_mark=False,
            is_rejected=True,
            assessed_at_utc=eff_clock,
        )

    return assess_option_quote_quality(
        quote,
        contract=contract,
        calendar=calendar,
        clock_utc=eff_clock,
        policy=policy,
    )


def assess_price_bar_quality(
    bar_or_payload: HistoricalPriceBar | Mapping[str, object],
    *,
    calendar: HistoricalExchangeCalendar | None = None,
    clock_utc: datetime | None = None,
) -> HistoricalQualityAssessment:
    """Validate and grade an underlying or derivative OHLCV bar or raw dictionary."""
    eff_clock = (
        validate_bounded_utc_timestamp(clock_utc, "clock_utc") if clock_utc is not None else None
    )
    findings: list[HistoricalValidationFinding] = []
    if isinstance(bar_or_payload, HistoricalPriceBar):
        bar = bar_or_payload
    elif isinstance(bar_or_payload, Mapping):
        origin = _extract_raw_origin(bar_or_payload)
        try:
            bar = HistoricalPriceBar.model_validate(bar_or_payload)
        except (ValidationError, HistoricalValidationError) as exc:
            msg = str(exc)
            if "NaN" in msg or "Infinity" in msg:
                code = HistoricalValidationCode.NON_FINITE_NUMERIC
            elif "low" in msg or "high" in msg:
                code = HistoricalValidationCode.INVALID_OHLC_ENVELOPE
            elif "available_at_utc" in msg:
                code = HistoricalValidationCode.FUTURE_AVAILABILITY_LEAK
            elif "volume" in msg or "open_interest" in msg:
                code = HistoricalValidationCode.NEGATIVE_SIZE_OR_VOLUME
            elif "positive" in msg.lower():
                code = HistoricalValidationCode.NON_POSITIVE_PRICE
            else:
                code = HistoricalValidationCode.INVALID_DECIMAL
            _add_finding(
                findings,
                code=code,
                severity=ValidationSeverity.ERROR,
                message=msg.splitlines()[0][:240],
            )
            return HistoricalQualityAssessment(
                grade=HistoricalDataGrade.REJECTED,
                data_origin=origin,
                findings=tuple(findings),
                is_accepted_for_execution=False,
                is_accepted_for_mark=False,
                is_rejected=True,
                assessed_at_utc=eff_clock,
            )
    else:
        raise HistoricalValidationError("bar_or_payload must be a HistoricalPriceBar or mapping.")

    inst_id = bar.canonical_instrument_id
    obs_ts = bar.observation_timestamp_utc
    origin = bar.provenance.data_origin

    if eff_clock is not None and bar.available_at_utc > eff_clock:
        _add_finding(
            findings,
            code=HistoricalValidationCode.FUTURE_AVAILABILITY_LEAK,
            severity=ValidationSeverity.ERROR,
            message="Price bar available_at_utc exceeds clock_utc.",
            field_name="available_at_utc",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )
    if bar.quality_status == DataQualityStatus.SUSPECT:
        _add_finding(
            findings,
            code=HistoricalValidationCode.SUSPECT_QUALITY_STATUS,
            severity=ValidationSeverity.ERROR,
            message="Price bar marked SUSPECT.",
            field_name="quality_status",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )
    if calendar is not None:
        local_d = calendar.local_date(obs_ts)
        if not calendar.is_trading_day(local_d, known_as_of_utc=eff_clock):
            _add_finding(
                findings,
                code=HistoricalValidationCode.NON_TRADING_CALENDAR_DAY,
                severity=ValidationSeverity.ERROR,
                message=f"Bar date {local_d.isoformat()} is a non-trading calendar day.",
                field_name="observation_timestamp_utc",
                instrument_id=inst_id,
                obs_ts=obs_ts,
            )
    if origin in _NON_SILVER_ORIGINS:
        _add_finding(
            findings,
            code=HistoricalValidationCode.SYNTHETIC_OR_ESTIMATED_DATA,
            severity=ValidationSeverity.WARNING,
            message=f"Price bar uses non-observed DataOrigin '{origin.value}'.",
            field_name="provenance.data_origin",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )
    elif origin != DataOrigin.OBSERVED:
        _add_finding(
            findings,
            code=HistoricalValidationCode.NON_OBSERVED_DATA_ORIGIN,
            severity=ValidationSeverity.WARNING,
            message=f"Price bar DataOrigin '{origin.value}' capped below GOLD.",
            field_name="provenance.data_origin",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )
    if bar.quality_status == DataQualityStatus.STALE:
        _add_finding(
            findings,
            code=HistoricalValidationCode.STALE_OBSERVATION,
            severity=ValidationSeverity.WARNING,
            message="Price bar carries STALE quality status.",
            field_name="quality_status",
            instrument_id=inst_id,
            obs_ts=obs_ts,
        )

    is_stale = bar.quality_status in (
        DataQualityStatus.STALE,
        DataQualityStatus.PARTIAL,
        DataQualityStatus.INDICATIVE,
    )
    has_error = any(f.severity == ValidationSeverity.ERROR for f in findings)
    if has_error:
        return HistoricalQualityAssessment(
            grade=HistoricalDataGrade.REJECTED,
            data_origin=origin,
            findings=tuple(findings),
            is_accepted_for_execution=False,
            is_accepted_for_mark=False,
            is_rejected=True,
            assessed_at_utc=eff_clock,
        )
    if origin in _NON_SILVER_ORIGINS:
        grade = HistoricalDataGrade.BRONZE
        exec_ok = False
    elif origin == DataOrigin.OBSERVED and not is_stale:
        grade = HistoricalDataGrade.GOLD
        exec_ok = True
    else:
        grade = HistoricalDataGrade.SILVER
        exec_ok = True
    return HistoricalQualityAssessment(
        grade=grade,
        data_origin=origin,
        findings=tuple(findings),
        is_accepted_for_execution=exec_ok,
        is_accepted_for_mark=True,
        is_rejected=False,
        assessed_at_utc=eff_clock,
    )


def detect_duplicate_quotes(
    quotes: Sequence[HistoricalOptionQuote],
) -> tuple[HistoricalValidationFinding, ...]:
    """Detect duplicate `(canonical_instrument_id, quote_timestamp_utc)` entries within bounds."""
    validated = validate_sequence_input(quotes, "quotes", max_items=MAX_BATCH_OBSERVATIONS)
    seen: dict[tuple[str, datetime], int] = {}
    findings: list[HistoricalValidationFinding] = []
    for idx, item in enumerate(validated):
        if not isinstance(item, HistoricalOptionQuote):
            raise HistoricalValidationError(
                f"quotes[{idx}] must be a HistoricalOptionQuote instance."
            )
        key = (item.canonical_instrument_id, item.quote_timestamp_utc)
        if key in seen:
            _add_finding(
                findings,
                code=HistoricalValidationCode.DUPLICATE_OBSERVATION,
                severity=ValidationSeverity.ERROR,
                message=(
                    f"Duplicate quote at index {idx} (matches index {seen[key]}) for "
                    f"({key[0]}, {key[1].isoformat()})."
                ),
                field_name="quote_timestamp_utc",
                instrument_id=key[0],
                obs_ts=item.observation_timestamp_utc,
            )
        else:
            seen[key] = idx
    return tuple(findings)


def validate_instrument_lifecycle_chain(
    versions: Sequence[HistoricalInstrumentVersion],
    actions: Sequence[CorporateActionRecord] = (),
) -> tuple[HistoricalValidationFinding, ...]:
    """Validate version continuity, non-overlapping windows & corporate-action linkage."""
    raw_vers = validate_sequence_input(
        versions, "versions", max_items=MAX_VERSION_CHAIN_LENGTH, min_items=1
    )
    raw_acts = validate_sequence_input(actions, "actions", max_items=MAX_VERSION_CHAIN_LENGTH)
    parsed_vers: list[HistoricalInstrumentVersion] = []
    for idx, item in enumerate(raw_vers):
        if not isinstance(item, HistoricalInstrumentVersion):
            raise HistoricalValidationError(f"versions[{idx}] must be HistoricalInstrumentVersion.")
        parsed_vers.append(item)

    action_by_id: dict[str, CorporateActionRecord] = {}
    for idx, act in enumerate(raw_acts):
        if not isinstance(act, CorporateActionRecord):
            raise HistoricalValidationError(f"actions[{idx}] must be CorporateActionRecord.")
        action_by_id[act.corporate_action_id] = act

    by_id = {v.canonical_instrument_id: v for v in parsed_vers}
    findings: list[HistoricalValidationFinding] = []
    if len(by_id) != len(parsed_vers):
        _add_finding(
            findings,
            code=HistoricalValidationCode.INVALID_VERSION_CHAIN,
            severity=ValidationSeverity.ERROR,
            message="Duplicate canonical_instrument_id entries detected in lifecycle chain.",
        )

    # Group per underlying + instrument_kind to inspect non-overlapping active transitions
    groups: dict[tuple[str, str, str], list[HistoricalInstrumentVersion]] = {}
    for v in parsed_vers:
        groups.setdefault((v.underlying_id, v.exchange, v.segment), []).append(v)

        if v.revision_link is not None:
            prev_id = v.revision_link.previous_canonical_id
            if prev_id is not None and prev_id not in by_id:
                _add_finding(
                    findings,
                    code=HistoricalValidationCode.INVALID_VERSION_CHAIN,
                    severity=ValidationSeverity.ERROR,
                    message=(
                        f"Version '{v.canonical_instrument_id}' links to unknown "
                        f"predecessor '{prev_id}'."
                    ),
                    instrument_id=v.canonical_instrument_id,
                )
            elif prev_id is not None:
                prev_v = by_id[prev_id]
                if prev_v.effective_to_utc != v.effective_from_utc:
                    _add_finding(
                        findings,
                        code=HistoricalValidationCode.INVALID_VERSION_CHAIN,
                        severity=ValidationSeverity.ERROR,
                        message=(
                            f"Predecessor '{prev_id}' effective_to_utc must align exactly with "
                            f"'{v.canonical_instrument_id}' effective_from_utc."
                        ),
                        instrument_id=v.canonical_instrument_id,
                    )
            ca_id = v.revision_link.corporate_action_id
            if ca_id is not None and action_by_id and ca_id not in action_by_id:
                _add_finding(
                    findings,
                    code=HistoricalValidationCode.INVALID_VERSION_CHAIN,
                    severity=ValidationSeverity.ERROR,
                    message=(
                        f"Version '{v.canonical_instrument_id}' references unknown "
                        f"action '{ca_id}'."
                    ),
                    instrument_id=v.canonical_instrument_id,
                )

    for (_uid, _exc, _seg), group in groups.items():
        # Check same kind & strike-less equity/index symbol chains or linked versions
        ordered = sorted(group, key=lambda x: x.effective_from_utc)
        for idx in range(1, len(ordered)):
            prev = ordered[idx - 1]
            curr = ordered[idx]
            if (
                prev.instrument_kind == curr.instrument_kind
                and prev.trading_symbol == curr.trading_symbol
                and prev.exchange_token == curr.exchange_token
            ) and (
                prev.effective_to_utc is None or prev.effective_to_utc > curr.effective_from_utc
            ):
                _add_finding(
                    findings,
                    code=HistoricalValidationCode.INVALID_VERSION_CHAIN,
                    severity=ValidationSeverity.ERROR,
                    message=(
                        f"Overlapping effective windows for versions "
                        f"'{prev.canonical_instrument_id}' and '{curr.canonical_instrument_id}'."
                    ),
                    instrument_id=curr.canonical_instrument_id,
                )

    for act in action_by_id.values():
        if act.action_type == CorporateActionType.SYMBOL_CHANGE:
            matched = any(
                v.revision_link is not None
                and v.revision_link.corporate_action_id == act.corporate_action_id
                and v.trading_symbol == act.new_symbol
                and v.revision_link.previous_symbol == act.old_symbol
                for v in parsed_vers
            )
            if not matched:
                _add_finding(
                    findings,
                    code=HistoricalValidationCode.INVALID_VERSION_CHAIN,
                    severity=ValidationSeverity.ERROR,
                    message=(
                        f"SYMBOL_CHANGE action '{act.corporate_action_id}' lacks matching "
                        "linked version."
                    ),
                )

    return tuple(findings)


def _apply_batch_duplicate_check(
    res: HistoricalQualityAssessment,
    *,
    inst_id: str,
    quote_ts: datetime,
    obs_ts: datetime | None,
    idx: int,
    seen_keys: dict[tuple[str, datetime], int],
    dup_findings: list[HistoricalValidationFinding],
    eff_clock: datetime | None,
) -> HistoricalQualityAssessment:
    key = (inst_id, quote_ts)
    if key in seen_keys:
        dup_finding = HistoricalValidationFinding(
            code=HistoricalValidationCode.DUPLICATE_OBSERVATION,
            severity=ValidationSeverity.ERROR,
            message=(
                f"Duplicate observation in batch at index {idx} (matches index {seen_keys[key]})."
            ),
            field_name="quote_timestamp_utc",
            instrument_id=key[0],
            observation_timestamp_utc=obs_ts,
        )
        dup_findings.append(dup_finding)
        return HistoricalQualityAssessment(
            grade=HistoricalDataGrade.REJECTED,
            data_origin=res.data_origin,
            findings=(*res.findings, dup_finding),
            is_accepted_for_execution=False,
            is_accepted_for_mark=False,
            is_rejected=True,
            assessed_at_utc=eff_clock,
        )
    seen_keys[key] = idx
    return res


def validate_option_quote_batch(
    items: Sequence[HistoricalOptionQuote | Mapping[str, object]],
    *,
    contracts_by_id: Mapping[str, HistoricalOptionContract] | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
    clock_utc: datetime | None = None,
    policy: QualityPolicyConfig | None = None,
) -> BatchValidationReport:
    """Validate and grade a bounded batch of quotes without silently dropping records."""
    validated_seq = validate_sequence_input(items, "items", max_items=MAX_BATCH_OBSERVATIONS)
    eff_clock = (
        validate_bounded_utc_timestamp(clock_utc, "clock_utc") if clock_utc is not None else None
    )
    contract_map = contracts_by_id or {}

    assessments: list[HistoricalQualityAssessment] = []
    seen_keys: dict[tuple[str, datetime], int] = {}
    dup_findings: list[HistoricalValidationFinding] = []
    rejected_indices: list[int] = []
    counts = {
        HistoricalDataGrade.GOLD: 0,
        HistoricalDataGrade.SILVER: 0,
        HistoricalDataGrade.BRONZE: 0,
        HistoricalDataGrade.REJECTED: 0,
    }

    for idx, item in enumerate(validated_seq):
        if isinstance(item, HistoricalOptionQuote):
            contract = contract_map.get(item.canonical_instrument_id)
            res = assess_option_quote_quality(
                item,
                contract=contract,
                calendar=calendar,
                clock_utc=eff_clock,
                policy=policy,
            )
            if not res.is_rejected:
                res = _apply_batch_duplicate_check(
                    res,
                    inst_id=item.canonical_instrument_id,
                    quote_ts=item.quote_timestamp_utc,
                    obs_ts=item.observation_timestamp_utc,
                    idx=idx,
                    seen_keys=seen_keys,
                    dup_findings=dup_findings,
                    eff_clock=eff_clock,
                )
        elif isinstance(item, Mapping):
            raw_id = item.get("canonical_instrument_id")
            contract = contract_map.get(raw_id) if isinstance(raw_id, str) else None
            res = validate_raw_quote_payload(
                item,
                contract=contract,
                calendar=calendar,
                clock_utc=eff_clock,
                policy=policy,
            )
            raw_qt = item.get("quote_timestamp_utc")
            if not res.is_rejected and isinstance(raw_id, str) and raw_qt is not None:
                try:
                    qt_parsed = validate_bounded_utc_timestamp(raw_qt, "quote_timestamp_utc")
                    res = _apply_batch_duplicate_check(
                        res,
                        inst_id=raw_id.strip(),
                        quote_ts=qt_parsed,
                        obs_ts=None,
                        idx=idx,
                        seen_keys=seen_keys,
                        dup_findings=dup_findings,
                        eff_clock=eff_clock,
                    )
                except HistoricalValidationError:
                    pass
        else:
            raise HistoricalValidationError(
                f"items[{idx}] must be HistoricalOptionQuote or Mapping."
            )

        counts[res.grade] += 1
        if res.is_rejected:
            rejected_indices.append(idx)
        assessments.append(res)

    return BatchValidationReport(
        total_count=len(assessments),
        gold_count=counts[HistoricalDataGrade.GOLD],
        silver_count=counts[HistoricalDataGrade.SILVER],
        bronze_count=counts[HistoricalDataGrade.BRONZE],
        rejected_count=counts[HistoricalDataGrade.REJECTED],
        assessments=tuple(assessments),
        duplicate_findings=tuple(dup_findings),
        rejected_indices=tuple(rejected_indices),
    )

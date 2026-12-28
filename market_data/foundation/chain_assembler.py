"""Strict historical option-chain snapshot assembly without quote fabrication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from market_data.foundation._common import (
    MAX_IDENTIFIER_LENGTH,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_strict_int,
)
from market_data.foundation.enums import ChainAssemblyMode
from market_data.foundation.exceptions import ChainAssemblyError
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    DataOrigin,
    HistoricalDataGrade,
    HistoricalValidationCode,
)
from market_data.historical.quality import HistoricalQualityAssessment, QualityPolicyConfig
from market_data.historical.quotes import (
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalUnderlyingObservation,
)
from market_data.historical.validation import assess_option_quote_quality

__all__ = [
    "ChainAssemblyRejectedQuote",
    "ChainAssemblyResult",
    "assemble_option_chain_snapshot",
]


class ChainAssemblyRejectedQuote(BaseModel):
    """Structured rejection detail for an excluded option quote during chain assembly."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    reason_code: HistoricalValidationCode
    reason: str


class ChainAssemblyResult(BaseModel):
    """Audit-complete result from reconstructing HistoricalOptionChainSnapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot: HistoricalOptionChainSnapshot
    mode: ChainAssemblyMode
    total_input_quotes: int
    accepted_quote_count: int
    rejected_quote_count: int
    rejected_quotes: tuple[ChainAssemblyRejectedQuote, ...]
    assessments: tuple[HistoricalQualityAssessment, ...]
    grade_counts: Mapping[str, int]
    contains_executable_l1_quotes: bool
    warnings: tuple[str, ...]


def assemble_option_chain_snapshot(
    *,
    snapshot_id: str,
    underlying: HistoricalUnderlyingObservation,
    quotes: Sequence[HistoricalOptionQuote],
    mode: ChainAssemblyMode,
    contracts_by_id: Mapping[str, HistoricalOptionContract] | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
    clock_utc: datetime | None = None,
    policy: QualityPolicyConfig | None = None,
    max_synchrony_lag_seconds: int = 5,
    strict_reject_bad_quotes: bool = False,
) -> ChainAssemblyResult:
    """Reconstruct HistoricalOptionChainSnapshot strictly preserving EOD vs L1 distinction.

    Guarantees:
    - EOD settlement quotes (`DataOrigin.EXCHANGE_SETTLEMENT`) NEVER carry fabricated `bid`/`ask`,
      `bid_size`/`ask_size`, or `observed_implied_volatility`, and NEVER yield `GOLD` L1 status.
    - `ChainAssemblyMode.OBSERVED_L1_QUOTES` strictly rejects settlement-only/synthetic/one-sided/
      zero-size/crossed/asynchronous-spot quotes.
    """
    clean_sid = validate_bounded_text(snapshot_id, "snapshot_id", max_length=MAX_IDENTIFIER_LENGTH)
    if not isinstance(underlying, HistoricalUnderlyingObservation):
        raise ChainAssemblyError("underlying must be a HistoricalUnderlyingObservation.")
    if not quotes:
        raise ChainAssemblyError("Cannot assemble HistoricalOptionChainSnapshot from empty quotes.")
    eff_policy = policy or QualityPolicyConfig()
    eff_lag = validate_strict_int(
        max_synchrony_lag_seconds, "max_synchrony_lag_seconds", minimum=0, maximum=86_400
    )
    eff_clock = (
        validate_bounded_utc_timestamp(clock_utc, "clock_utc") if clock_utc is not None else None
    )
    if eff_clock is not None and not underlying.is_visible_at(eff_clock):
        raise ChainAssemblyError(
            f"Underlying observation available_at_utc ({underlying.available_at_utc.isoformat()}) "
            f"exceeds causal clock ({eff_clock.isoformat()})."
        )

    accepted: list[HistoricalOptionQuote] = []
    assessments: list[HistoricalQualityAssessment] = []
    rejected: list[ChainAssemblyRejectedQuote] = []
    grade_counts: dict[str, int] = {}
    warnings: list[str] = []

    if mode == ChainAssemblyMode.EOD_SETTLEMENT_AS_AVAILABLE:
        warnings.append(
            "EOD_SETTLEMENT_NOT_L1: assembled option chain lacks observed L1 bid/ask quotes "
            "and cannot produce OBSERVED_L1_SIZE fills."
        )

    for q in quotes:
        con = contracts_by_id.get(q.canonical_instrument_id) if contracts_by_id else None
        if contracts_by_id is not None and con is None:
            rej = ChainAssemblyRejectedQuote(
                canonical_instrument_id=q.canonical_instrument_id,
                reason_code=HistoricalValidationCode.INSTRUMENT_MISMATCH,
                reason=f"Contract '{q.canonical_instrument_id}' missing from catalog.",
            )
            rejected.append(rej)
            continue

        if con is not None and con.underlying_instrument_id != underlying.underlying_id:
            rej = ChainAssemblyRejectedQuote(
                canonical_instrument_id=q.canonical_instrument_id,
                reason_code=HistoricalValidationCode.INSTRUMENT_MISMATCH,
                reason=(
                    f"Contract underlying '{con.underlying_instrument_id}' mismatches "
                    f"snapshot underlying '{underlying.underlying_id}'."
                ),
            )
            rejected.append(rej)
            continue

        # Check mode-specific epistemic constraints before Phase 10 quality assessment
        if mode == ChainAssemblyMode.EOD_SETTLEMENT_AS_AVAILABLE:
            if q.provenance.data_origin not in (
                DataOrigin.EXCHANGE_SETTLEMENT,
                DataOrigin.SYNTHETIC,
            ):
                rejected.append(
                    ChainAssemblyRejectedQuote(
                        canonical_instrument_id=q.canonical_instrument_id,
                        reason_code=HistoricalValidationCode.INSTRUMENT_MISMATCH,
                        reason=(
                            f"EOD mode prohibits mixing origin '{q.provenance.data_origin.value}'."
                        ),
                    )
                )
                continue
            if (
                q.bid is not None
                or q.ask is not None
                or q.bid_size is not None
                or q.ask_size is not None
                or q.observed_implied_volatility is not None
            ):
                rejected.append(
                    ChainAssemblyRejectedQuote(
                        canonical_instrument_id=q.canonical_instrument_id,
                        reason_code=HistoricalValidationCode.UNVERIFIED_PROVIDER_ANALYTICS,
                        reason=(
                            "EOD settlement quote illegally carries bid/ask or provider IV fields."
                        ),
                    )
                )
                continue
        else:
            # OBSERVED_L1_QUOTES requires genuine observed two-sided L1 quotes + sizes
            if q.provenance.data_origin != DataOrigin.OBSERVED:
                rejected.append(
                    ChainAssemblyRejectedQuote(
                        canonical_instrument_id=q.canonical_instrument_id,
                        reason_code=HistoricalValidationCode.NON_OBSERVED_DATA_ORIGIN,
                        reason=(
                            f"OBSERVED_L1_QUOTES rejects origin '{q.provenance.data_origin.value}'."
                        ),
                    )
                )
                continue
            if not q.has_executable_sizes:
                rejected.append(
                    ChainAssemblyRejectedQuote(
                        canonical_instrument_id=q.canonical_instrument_id,
                        reason_code=HistoricalValidationCode.MISSING_QUOTE_SIZES,
                        reason="OBSERVED_L1_QUOTES requires two-sided bid/ask and positive sizes.",
                    )
                )
                continue
            spot_ts = q.underlying_timestamp_utc or underlying.observation_timestamp_utc
            lag = abs((q.observation_timestamp_utc - spot_ts).total_seconds())
            und_lag = abs(
                (q.observation_timestamp_utc - underlying.observation_timestamp_utc).total_seconds()
            )
            if lag > eff_lag or und_lag > eff_lag:
                rejected.append(
                    ChainAssemblyRejectedQuote(
                        canonical_instrument_id=q.canonical_instrument_id,
                        reason_code=HistoricalValidationCode.ASYNCHRONOUS_SPOT_LAG,
                        reason=(
                            f"Spot-to-option lag ({max(lag, und_lag):.2f}s) exceeds "
                            f"max_synchrony_lag_seconds ({eff_lag}s)."
                        ),
                    )
                )
                continue

        assess = assess_option_quote_quality(
            q,
            contract=con,
            calendar=calendar,
            clock_utc=eff_clock,
            policy=eff_policy,
        )
        if assess.is_rejected:
            msg = assess.findings[0].message if assess.findings else "Failed quality gate."
            code = (
                assess.findings[0].code
                if assess.findings
                else HistoricalValidationCode.SUSPECT_QUALITY_STATUS
            )
            rejected.append(
                ChainAssemblyRejectedQuote(
                    canonical_instrument_id=q.canonical_instrument_id,
                    reason_code=code,
                    reason=msg,
                )
            )
            continue

        # Inject underlying price consistency check when quote omits underlying_spot_price
        if (
            q.underlying_spot_price is not None
            and q.underlying_spot_price != underlying.price
            and mode == ChainAssemblyMode.EOD_SETTLEMENT_AS_AVAILABLE
        ):
            warnings.append(
                f"Spot difference noted on {q.canonical_instrument_id}: "
                f"quote={q.underlying_spot_price} vs underlying={underlying.price}."
            )

        accepted.append(q)
        assessments.append(assess)
        gkey = assess.grade.value
        grade_counts[gkey] = grade_counts.get(gkey, 0) + 1

    if strict_reject_bad_quotes and rejected:
        first = rejected[0]
        raise ChainAssemblyError(
            f"Strict chain assembly rejected {len(rejected)} quote(s); "
            f"first={first.canonical_instrument_id}: {first.reason}"
        )
    if not accepted:
        raise ChainAssemblyError(
            f"No valid option quotes remained for chain snapshot '{clean_sid}' "
            f"({len(rejected)} rejected)."
        )

    max_avail = max([underlying.available_at_utc, *(q.available_at_utc for q in accepted)])
    snap = HistoricalOptionChainSnapshot(
        snapshot_id=clean_sid,
        underlying=underlying,
        quotes=tuple(accepted),
        observation_timestamp_utc=underlying.observation_timestamp_utc,
        available_at_utc=max_avail,
        source=underlying.provenance.source,
    )
    has_l1 = mode == ChainAssemblyMode.OBSERVED_L1_QUOTES and any(
        a.grade == HistoricalDataGrade.GOLD for a in assessments
    )
    return ChainAssemblyResult(
        snapshot=snap,
        mode=mode,
        total_input_quotes=len(quotes),
        accepted_quote_count=len(accepted),
        rejected_quote_count=len(rejected),
        rejected_quotes=tuple(rejected),
        assessments=tuple(assessments),
        grade_counts=grade_counts,
        contains_executable_l1_quotes=has_l1,
        warnings=tuple(dict.fromkeys(warnings)),
    )

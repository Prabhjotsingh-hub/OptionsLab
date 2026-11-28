# ADR-004: Timezone and Date Handling

## Status
Accepted (Phase 1)

## Context
Options contracts expire on specific calendar dates (with exchange-specific settlement cutoffs), while trades, positions, market quotes, and calculation runs occur at specific moments in time across global timezones. Mixing naive datetimes, timezone-aware datetimes, and calendar dates leads to subtle bugs in time-to-expiry ($T$) calculations and audit trails.

## Decision
1. **Date-Only Expirations (`datetime.date`)**: `OptionContract.expiration_date` is strictly a `datetime.date`. Validators reject `datetime.datetime` objects and timestamp strings so timestamps are never silently truncated into calendar dates.
2. **Timezone-Aware UTC Event Timestamps (`datetime.datetime`)**: All event and observation timestamps (`OptionPosition.created_at`, `Strategy.created_at`, `MarketQuote.quote_timestamp`, `CalculationResult.calculated_at`) must be timezone-aware `datetime` instances. Naive datetimes and date-only values are rejected, and all valid timestamps are normalized to `datetime.UTC`.
3. **Static Enforcement**: Ruff rule `DTZ` (`flake8-datetimez`) is enabled in `pyproject.toml` to prevent accidental creation of naive datetimes in application code.

## Alternatives Considered
1. **Store `expiration_date` as a UTC `datetime` defaulted to `00:00:00Z` or `16:00:00 EST`**: Fabricates an arbitrary cutoff timestamp when only an expiration date is known, and conflates exchange-local settlement rules with contract identity.
2. **Allow naive datetimes and assume local system timezone**: Breaks reproducibility across machines running in different timezones (e.g., developer workstation in IST vs. CI runner in UTC vs. US exchange in ET).

## Reasoning
Distinguishing calendar expiration dates (`date`) from UTC point-in-time events (`datetime`) preserves exact contract semantics while guaranteeing unambiguous ordering and reproducibility for market quotes and calculation logs.

## Consequences
- All stored timestamps across domain models and structured logs use UTC.
- Future time-to-expiry ($T$) calculators will explicitly combine `OptionContract.expiration_date` with an explicit valuation timestamp and documented exchange cutoff convention rather than relying on implicit midnight timestamps.

## Known Trade-offs
- Callers must attach a timezone (e.g., `datetime.now(tz=UTC)`) to all timestamp inputs.

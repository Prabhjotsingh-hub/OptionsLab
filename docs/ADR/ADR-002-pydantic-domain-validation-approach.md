# ADR-002: Pydantic v2 Domain Validation Approach

## Status
Accepted (Phase 1 — Updated in Phase 1 Remediation)

## Context
Financial analytics systems require rigorous input validation: option strikes and multipliers must be strictly positive, position quantities cannot be negative, currencies must be valid ISO 4217 codes and match across contracts and positions, strategy legs must share a consistent underlying asset and currency, market quotes must satisfy price and size consistency invariants, and failed calculations must never expose valid numerical payloads.

## Decision
1. **Immutable Pydantic v2 Models**: We implement all domain entities (`UnderlyingAsset`, `OptionContract`, `OptionPosition`, `StrategyLeg`, `Strategy`, `MarketQuote`, `CalculationResult`) as immutable Pydantic v2 `BaseModel` classes (`ConfigDict(frozen=True, extra="forbid")`), backed by centralized deterministic validator functions in `core/validators.py` and cross-field `@model_validator(mode="after")` checks.
2. **Deep Immutability for Collections & Metadata**: Sequences are stored as immutable `tuple` instances, and `metadata` mappings (`OptionContract.metadata`, `Strategy.metadata`) are wrapped in `types.MappingProxyType` with a `@field_serializer` that emits plain `dict[str, str]` during `model_dump()` and `model_dump(mode="json")`.
3. **Dual-Inheritance Domain Validation Exceptions**: `DomainValidationError` inherits from both `DomainError` (`OptionsLabError`) and Python's built-in `ValueError`. Subclasses (`CurrencyMismatchError`, `StrategyConsistencyError`, `QuoteConsistencyError`) are raised directly by validators so callers invoking validators directly can catch typed domain exceptions while Pydantic v2 still wraps them into `pydantic.ValidationError` on model construction.
4. **Leg-Level Multipliers with Strategy Uniformity Indicator**: `Strategy` enforces identical `underlying_asset_id` and `currency` across all legs while allowing each `StrategyLeg` to use its own `contract.multiplier`, exposing `Strategy.has_uniform_multiplier: bool` to flag heterogeneous multipliers explicitly.

## Alternatives Considered
1. **Standard library `@dataclass(frozen=True)` with manual `__post_init__` checks**: Avoids third-party dependency in `core/`, but requires custom serialization/deserialization logic and lacks standardized structured validation error reporting (`ValidationError`) and seamless schema generation.
2. **ORM-backed domain models (SQLAlchemy declarative models as domain entities)**: Couples pure financial logic to persistence schemas and mutable database session state.

## Reasoning
Pydantic v2 provides high-performance schema validation, native JSON/dictionary serialization, first-class MyPy plugin support (`pydantic.mypy`), and clear field- and model-level error diagnostics. Wrapping `metadata` in `MappingProxyType` closes the in-place `dict` mutation loophole of shallow `frozen=True` models without sacrificing JSON serialization.

## Consequences
- Every domain object in memory is deeply immutable and guaranteed to satisfy both field-level constraints and multi-field invariants.
- Explicit cash-flow properties (`signed_premium_cash_flow`, `net_initial_cash_flow`) on `OptionPosition`, `StrategyLeg`, and `Strategy` establish an unambiguous accounting contract for future calculation engines.

## Known Trade-offs
- Constructing domain models performs validation eagerly on instantiation; high-frequency inner loops in future Monte Carlo or grid engines should extract validated primitive arrays once at the service boundary rather than instantiating Pydantic models inside tight numerical loops.

# OptionsLab — Domain Model Specification

## 1. Domain Model Overview

The OptionsLab domain layer (`core/models/`) is built on deeply immutable (`frozen=True`, `extra="forbid"`, `tuple` sequences, and `MappingProxyType` metadata) Pydantic v2 models that enforce structural and financial invariants at construction time.

```mermaid
classDiagram
    class UnderlyingAsset {
        +str asset_id
        +str symbol
        +str display_name
        +AssetCategory category
        +str currency
        +str? exchange
    }

    class OptionContract {
        +str contract_id
        +str underlying_asset_id
        +OptionType option_type
        +Decimal strike_price
        +date expiration_date
        +ExerciseStyle exercise_style
        +Decimal multiplier
        +str currency
        +SettlementType? settlement_type
        +Mapping~str,str~ metadata
    }

    class OptionPosition {
        +str position_id
        +OptionContract contract
        +PositionDirection direction
        +Decimal quantity
        +Decimal entry_premium
        +Decimal transaction_cost
        +str currency
        +datetime created_at
        +direction_sign() int
        +premium_per_contract() Decimal
        +total_entry_premium() Decimal
        +signed_premium_cash_flow() Decimal
        +net_initial_cash_flow() Decimal
    }

    class StrategyLeg {
        +OptionContract contract
        +PositionDirection direction
        +Decimal quantity
        +Decimal entry_premium
        +Decimal transaction_cost
        +direction_sign() int
        +premium_per_contract() Decimal
        +total_entry_premium() Decimal
        +signed_premium_cash_flow() Decimal
        +net_initial_cash_flow() Decimal
    }

    class Strategy {
        +str strategy_id
        +str name
        +str description
        +tuple~StrategyLeg~ legs
        +datetime created_at
        +Mapping~str,str~ metadata
        +has_uniform_multiplier() bool
        +total_transaction_cost() Decimal
        +net_premium_cash_flow() Decimal
        +net_initial_cash_flow() Decimal
    }

    class MarketQuote {
        +str instrument_id
        +Decimal? bid
        +Decimal? ask
        +Decimal? last_price
        +Decimal? bid_size
        +Decimal? ask_size
        +datetime quote_timestamp
        +str source
        +str currency
        +DataQualityStatus quality_status
        +mid_price() Decimal?
        +spread() Decimal?
    }

    class CalculationResult {
        +str calculation_id
        +CalculationType calculation_type
        +CalculationStatus status
        +datetime calculated_at
        +CalculationAssumptions assumptions
        +tuple~CalculationInputReference~ input_references
        +CalculationPayload? payload
        +tuple~CalculationWarning~ warnings
        +CalculationErrorDetail? error
    }

    OptionContract ..> UnderlyingAsset : references underlying_asset_id
    OptionPosition *-- OptionContract : holds contract
    Strategy *-- "1..*" StrategyLeg : contains legs
    StrategyLeg *-- OptionContract : references contract
```

---

## 2. Exception Hierarchy (`core/exceptions.py`)

- `OptionsLabError(Exception)`
  - `DomainError(OptionsLabError)`
    - `DomainValidationError(DomainError, ValueError)`: Dual inheritance allows direct callers of `core.validators` to catch `DomainValidationError` while Pydantic v2 validators aggregate raised errors into `pydantic.ValidationError` (preserving the exact domain exception instance in `err["ctx"]["error"]`).
      - `CurrencyMismatchError(DomainValidationError)`
      - `StrategyConsistencyError(DomainValidationError)`
      - `QuoteConsistencyError(DomainValidationError)`
  - `ConfigurationError(OptionsLabError)`

---

## 3. Entity Specifications & Validation Rules

### 3.1 `UnderlyingAsset` (`core/models/asset.py`)
Represents the underlying instrument (equity, index, ETF, future, FX pair, or commodity).
- `asset_id: str`: Unique internal identifier (trimmed, non-blank, printable characters only).
- `symbol: str`: Trading symbol normalized to uppercase (`^[A-Z0-9][A-Z0-9._/\-]{0,31}$`).
- `display_name: str`: Human-readable name (trimmed, case preserved, non-blank, printable).
- `category: AssetCategory`: Explicit asset classification (`EQUITY`, `INDEX`, `ETF`, `FUTURE`, `FX`, `COMMODITY`).
- `currency: str`: Validated 3-letter ISO 4217 currency code.
- `exchange: str | None`: Optional exchange / MIC identifier (normalized to uppercase when present; blank strings rejected).

### 3.2 `OptionContract` (`core/models/option.py`)
Represents a specific option contract specification.
- `contract_id: str`: Unique contract identifier (non-blank, printable).
- `underlying_asset_id: str`: Identifier of the underlying asset (non-blank, printable).
- `option_type: OptionType`: `CALL` or `PUT` (required).
- `strike_price: Decimal`: Strictly positive (`> 0`), finite `Decimal` per unit of underlying (raw `float` rejected).
- `expiration_date: date`: Calendar `date` (`datetime` instances and timestamps are rejected).
- `exercise_style: ExerciseStyle`: `EUROPEAN`, `AMERICAN`, or `BERMUDAN` (required; never silently defaulted).
- `multiplier: Decimal`: Strictly positive (`> 0`), finite `Decimal` contract multiplier (required; never silently defaulted to `100`).
- `currency: str`: Validated 3-letter ISO 4217 currency code.
- `settlement_type: SettlementType | None`: Optional `PHYSICAL` or `CASH` settlement indicator.
- `metadata: Mapping[str, str]`: Deeply immutable `MappingProxyType` mapping of non-blank printable string keys to string values; serializes to a plain `dict[str, str]` in `model_dump()` and `model_dump(mode="json")`.

### 3.3 `OptionPosition` (`core/models/position.py`)
Represents a long or short holding in an `OptionContract`.
- `position_id: str`: Unique position identifier (non-blank).
- `contract: OptionContract`: Embedded validated contract reference.
- `direction: PositionDirection`: `LONG` or `SHORT`.
- `quantity: Decimal`: Strictly positive (`> 0`), finite `Decimal` number of contracts. Short positions must use `direction=PositionDirection.SHORT`, never negative quantity.
- `entry_premium: Decimal`: Non-negative (`>= 0`), finite `Decimal` option premium per single underlying unit.
- `transaction_cost: Decimal`: Non-negative (`>= 0`), finite `Decimal` total transaction cost for the position in `currency` (default `Decimal("0.00")`), always treated as a cash outflow.
- `currency: str`: Validated ISO 4217 currency code; **must equal `contract.currency`** (`CurrencyMismatchError`).
- `created_at: datetime`: Timezone-aware timestamp normalized to `UTC`.
- **Computed Properties**:
  - `direction_sign: int`: `+1` for `LONG`, `-1` for `SHORT`.
  - `premium_per_contract: Decimal`: `entry_premium * contract.multiplier` (unsigned gross magnitude `>= 0`).
  - `total_entry_premium: Decimal`: `entry_premium * contract.multiplier * quantity` (unsigned gross magnitude `>= 0`).
  - `signed_premium_cash_flow: Decimal`: `-total_entry_premium` for `LONG` (cash outflow / debit) and `+total_entry_premium` for `SHORT` (cash inflow / credit).
  - `net_initial_cash_flow: Decimal`: `signed_premium_cash_flow - transaction_cost`.

### 3.4 `StrategyLeg` & `Strategy` (`core/models/strategy.py`)
Represents a single-leg or multi-leg options strategy on a shared underlying asset.
- `StrategyLeg`:
  - `contract: OptionContract`
  - `direction: PositionDirection`
  - `quantity: Decimal` (`> 0`)
  - `entry_premium: Decimal` (`>= 0`, per option unit)
  - `transaction_cost: Decimal` (`>= 0`, total cost for the leg in `contract.currency`)
  - Computed properties: `direction_sign`, `premium_per_contract`, `total_entry_premium`, `signed_premium_cash_flow`, and `net_initial_cash_flow`.
- `Strategy`:
  - `strategy_id: str` (non-blank)
  - `name: str` (non-blank)
  - `description: str` (optional, defaults to `""`)
  - `legs: tuple[StrategyLeg, ...]` (non-empty immutable tuple; empty sequence rejected with `StrategyConsistencyError`)
  - `created_at: datetime` (timezone-aware UTC)
  - `metadata: Mapping[str, str]` (deeply immutable `MappingProxyType`)
  - **Cross-Leg Invariants**:
    1. At least one `StrategyLeg` is required (`StrategyConsistencyError`).
    2. Every leg's `contract.underlying_asset_id` must match the first leg's `underlying_asset_id` (`StrategyConsistencyError`).
    3. Every leg's `contract.currency` must match the first leg's `currency` (`CurrencyMismatchError`).
    4. Each leg uses its own `leg.contract.multiplier`; heterogeneous multipliers across legs on the same underlying and currency are supported.
  - **Computed Properties**:
    - `has_uniform_multiplier: bool`: `True` if all legs share the exact same `contract.multiplier`, `False` otherwise.
    - `total_transaction_cost: Decimal`: Sum of `leg.transaction_cost` across all legs (`>= 0`).
    - `net_premium_cash_flow: Decimal`: Sum of `leg.signed_premium_cash_flow` across all legs.
    - `net_initial_cash_flow: Decimal`: Sum of `leg.net_initial_cash_flow` across all legs.

### 3.5 `MarketQuote` (`core/models/market.py`)
Represents an observed market quote snapshot.
- `instrument_id: str`: Quoted asset or contract identifier (non-blank).
- `bid`, `ask`, `last_price`, `bid_size`, `ask_size`: Optional `Decimal >= 0` or `None`.
- `quote_timestamp: datetime`: Timezone-aware UTC quote timestamp.
- `source: str`: Data source identifier (non-blank).
- `currency: str`: ISO 4217 currency code.
- `quality_status: DataQualityStatus`: `VALID`, `STALE`, `INDICATIVE`, `PARTIAL`, or `SUSPECT`.
- **Cross-Field Invariants (`QuoteConsistencyError`)**:
  1. If both `bid` and `ask` are present (`not None`), `bid <= ask` is enforced.
  2. If `bid is None`, `bid_size` must be `None`.
  3. If `ask is None`, `ask_size` must be `None`.
  4. If `quality_status == DataQualityStatus.VALID`, at least one price (`bid`, `ask`, or `last_price`) must be non-null.
- **Computed Properties**: `mid_price` and `spread` return exact `Decimal` values when both `bid` and `ask` are present, or `None` when either side is missing.

### 3.6 `CalculationResult` (`core/models/result.py`)
Represents the strongly typed outcome and reproducibility envelope of any quantitative calculation.
- **State Machine Invariants**:
  - `CalculationStatus.SUCCESS`: `payload` must be present (`not None`), `error` must be `None`, and `warnings` must be empty.
  - `CalculationStatus.WARNING`: `payload` must be present (`not None`), `error` must be `None`, and `warnings` must contain at least one `CalculationWarning`.
  - `CalculationStatus.FAILED`: `payload` must be `None`, and `error` must be present (`not None`).

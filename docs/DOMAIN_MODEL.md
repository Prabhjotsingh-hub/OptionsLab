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

    class PayoffPoint {
        +Decimal expiry_price
        +Decimal intrinsic_value_per_unit
        +Decimal gross_payoff
        +Decimal expiry_payoff
        +Decimal net_pnl
        +Moneyness moneyness
    }

    class BreakEvenResult {
        +BreakEvenStatus status
        +Decimal? break_even_price
        +Decimal? lower_bound
        +Decimal? upper_bound
        +bool upper_unbounded
        +str? reason
    }

    class PayoffBound {
        +BoundStatus status
        +Decimal? net_pnl
        +is_unlimited() bool
    }

    class PositionPayoffReport {
        +str position_id
        +str contract_id
        +OptionType option_type
        +PositionDirection direction
        +str currency
        +Decimal net_initial_cash_flow
        +BreakEvenResult break_even
        +PayoffBound max_profit
        +PayoffBound max_loss
        +tuple~PayoffPoint~ series
        +has_unlimited_profit() bool
        +has_unlimited_loss() bool
    }

    OptionContract ..> UnderlyingAsset : references underlying_asset_id
    OptionPosition *-- OptionContract : holds contract
    PositionPayoffReport *-- BreakEvenResult : break_even
    PositionPayoffReport *-- PayoffBound : max_profit / max_loss
    PositionPayoffReport *-- "0..*" PayoffPoint : series
```

---

## 2. Exception Hierarchy (`core/exceptions.py`)

- `OptionsLabError(Exception)`
  - `DomainError(OptionsLabError)`
    - `DomainValidationError(DomainError, ValueError)`: Dual inheritance allows direct callers of `core.validators` and `core.payoff` to catch `DomainValidationError` while Pydantic v2 validators aggregate raised errors into `pydantic.ValidationError`.
      - `CurrencyMismatchError(DomainValidationError)`
      - `StrategyConsistencyError(DomainValidationError)`
      - `QuoteConsistencyError(DomainValidationError)`
      - `UnsupportedContractError(DomainValidationError, PayoffCalculationError)`
    - `PayoffCalculationError(DomainError)`
  - `ConfigurationError(OptionsLabError)`

---

## 3. Core Entities (`core/models/`)

### 3.1 `UnderlyingAsset` (`core/models/asset.py`)
- `asset_id: str`, `symbol: str`, `display_name: str`, `category: AssetCategory`, `currency: str`, `exchange: str | None`.

### 3.2 `OptionContract` (`core/models/option.py`)
- `contract_id: str`, `underlying_asset_id: str`, `option_type: OptionType`, `strike_price: Decimal` (`> 0`), `expiration_date: date`, `exercise_style: ExerciseStyle`, `multiplier: Decimal` (`> 0`), `currency: str`, `settlement_type: SettlementType | None`, `metadata: Mapping[str, str]` (immutable `MappingProxyType`).

### 3.3 `OptionPosition` (`core/models/position.py`)
- `position_id: str`, `contract: OptionContract`, `direction: PositionDirection`, `quantity: Decimal` (`> 0`), `entry_premium: Decimal` (`>= 0`, per unit), `transaction_cost: Decimal` (`>= 0`, total), `currency: str` (must match `contract.currency`), `created_at: datetime` (UTC).
- Computed properties: `direction_sign`, `premium_per_contract`, `total_entry_premium`, `signed_premium_cash_flow`, and `net_initial_cash_flow`.

### 3.4 `StrategyLeg` & `Strategy` (`core/models/strategy.py`)
- `StrategyLeg`: Single leg with `contract`, `direction`, `quantity`, `entry_premium`, `transaction_cost`, and cash-flow properties.
- `Strategy`: Multi-leg container enforcing non-empty legs, identical `underlying_asset_id`, and identical `currency` across legs, with `has_uniform_multiplier`, `total_transaction_cost`, `net_premium_cash_flow`, and `net_initial_cash_flow` properties.

### 3.5 `MarketQuote` (`core/models/market.py`)
- Observed quote snapshot enforcing `bid <= ask`, non-orphaned `bid_size`/`ask_size`, and at least one non-null price when `quality_status == DataQualityStatus.VALID`.

### 3.6 `CalculationResult` (`core/models/result.py`)
- Reproducibility envelope enforcing `SUCCESS`, `WARNING`, and `FAILED` payload/warning/error invariants.

---

## 4. Phase 2 Payoff Models (`core/models/payoff.py`)

### 4.1 `PayoffPoint`
Immutable evaluation of an `OptionPosition` at a single expiration spot price `expiry_price` ($S_T \ge 0$):
- `expiry_price: Decimal` ($\ge 0$)
- `intrinsic_value_per_unit: Decimal` ($\ge 0$)
- `gross_payoff: Decimal` ($\ge 0$, `intrinsic_value_per_unit * quantity * multiplier`)
- `expiry_payoff: Decimal` (`+gross_payoff` for `LONG`, `-gross_payoff` for `SHORT`)
- `net_pnl: Decimal` (`expiry_payoff + net_initial_cash_flow`)
- `moneyness: Moneyness` (`ITM`, `ATM`, or `OTM`)
- **Cross-Field Invariants**:
  1. `abs(expiry_payoff) == gross_payoff`.
  2. `intrinsic_value_per_unit == 0` $\iff$ `gross_payoff == 0` and `moneyness in {ATM, OTM}`.
  3. `intrinsic_value_per_unit > 0` $\iff$ `gross_payoff > 0` and `moneyness == ITM`.
  4. `expiry_price == 0` $\implies$ `moneyness != ATM` (since `strike_price > 0`).
  *(Design Note: `PayoffPoint` intentionally omits redundant `strike_price` and `option_type` fields on every grid point; position-level direction, option type, and cash-flow consistency across `series` are enforced by `PositionPayoffReport`).*

### 4.2 `BreakEvenResult`
Explicit representation of break-even analysis over $S_T \in [0, \infty)$:
- `status: BreakEvenStatus` (`UNIQUE`, `RANGE`, or `UNREACHABLE`)
- `break_even_price: Decimal | None` (required $\ge 0$ when `UNIQUE`; must be `None` when `RANGE` or `UNREACHABLE`)
- `lower_bound: Decimal | None` (required $\ge 0$ when `RANGE`; must be `None` otherwise)
- `upper_bound: Decimal | None` (required $\ge \text{lower\_bound}$ when `RANGE` and `upper_unbounded=False`; must be `None` otherwise)
- `upper_unbounded: bool` (`True` for $[K, \infty)$ put ranges; `False` otherwise)
- `reason: str | None` (required when `UNREACHABLE`, optional when `RANGE`, `None` when `UNIQUE`)

### 4.3 `PayoffBound`
Explicit representation of maximum profit ($\sup_{S_T \ge 0} \text{net\_pnl}(S_T)$) or maximum loss ($\inf_{S_T \ge 0} \text{net\_pnl}(S_T)$):
- `status: BoundStatus` (`FINITE` or `UNLIMITED`)
- `net_pnl: Decimal | None` (single authoritative signed net P&L extremum when `FINITE`; must be `None` when `UNLIMITED`)
- `is_unlimited: bool` property.

### 4.4 `PositionPayoffReport`
Complete summary returned by `analyze_position_payoff`:
- `position_id: str`, `contract_id: str`, `option_type: OptionType`, `direction: PositionDirection`, `currency: str`, `net_initial_cash_flow: Decimal`
- `break_even: BreakEvenResult`
- `max_profit: PayoffBound`
- `max_loss: PayoffBound`
- `series: tuple[PayoffPoint, ...]`
- `has_unlimited_profit: bool` and `has_unlimited_loss: bool` properties.
- **Cross-Field Invariants**:
  1. `LONG CALL` must have `UNLIMITED` `max_profit` and `FINITE` `max_loss`.
  2. `SHORT CALL` must have `FINITE` `max_profit` and `UNLIMITED` `max_loss`.
  3. `LONG PUT` and `SHORT PUT` must have `FINITE` `max_profit` and `FINITE` `max_loss`.
  4. When both bounds are `FINITE`, `max_loss.net_pnl <= max_profit.net_pnl`.
  5. Every point in `series` must satisfy direction sign consistency on `expiry_payoff` and `net_pnl == expiry_payoff + net_initial_cash_flow`.

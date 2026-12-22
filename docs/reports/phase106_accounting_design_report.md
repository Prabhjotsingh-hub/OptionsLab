# OptionsLab — Phase 10.6 Four-Ledger Accounting, Cash & Margin Engine, FIFO Trade Accounting & Expiry Settlement Design Report

**Baseline Commit:** `697e6e5bf845d18cf69ce9e30d162da9fd7d761b` (`master == origin/main`, clean working tree)  
**Verified Static & Regression Baseline:** `ruff check .`, `ruff format --check .` (`196 files`), `mypy .`, `mypy --strict .` (`164 source files`), `mypy --strict backtesting` (`22 source files`) all pass; prior full suite baseline `915 passed` (`87%` combined `core` + `market_data` + `backtesting` branch coverage).  
**Scope:** Deterministic, pure-`Decimal`, append-only four-ledger accounting engine (`backtesting/accounting/`), FIFO & specific-lot matching, mark-to-market valuation & provenance, effective-dated research margin & risk-state engine, European option cash/physical expiry settlement, cross-ledger reconciliation, and idempotent JSONL event-journal persistence & replay recovery. Zero modifications to `core/` (`ADR-003`), Phase 1–10.5 APIs, or live broker connectivity. Stage 10.7+ (statistical performance/walk-forward metrics & empirical VaR backtesting) is explicitly excluded.

---

## 1. Entry Audit & Dependency Boundaries

Inspection of `docs/BACKTESTING_ARCHITECTURE.md`, `docs/EXECUTION_MODEL.md`, `docs/HISTORICAL_DATA_REQUIREMENTS.md`, `docs/MODEL_VALIDATION_METHODOLOGY.md`, `core/payoff.py`, `core/pricing.py`, `core/greeks.py`, `core/models/portfolio.py`, `core/portfolio_risk.py`, `market_data/historical/`, `backtesting/events/`, and `backtesting/execution/` confirmed:

1. **Strict `core/` Preservation:** `core/` remains unmodified (`ADR-003`). Expiry intrinsic payoffs delegate strictly to `core.payoff.calculate_contract_expiry_payoff`; theoretical MTM pricing and Greeks integrate directly with `core.pricing.calculate_bsm_contract_price` and `core.greeks.calculate_bsm_contract_greeks`; read-only portfolio snapshots project cleanly into `core.models.portfolio.Portfolio` without duplicating `OptionPosition.net_initial_cash_flow` inside `PortfolioCashBalance` (`Phase 9.1` guard).
2. **AST Purity Requirements:** All modules in `backtesting/**/*.py` must avoid binary `float` literals, `datetime.now()` calls, and forbidden libraries (`sqlite3`, `numpy`, `scipy`, `pandas`, `random`, `httpx`, `websockets`, `requests`).
3. **Persistence Architecture Decision (Adhering to Phase 10.3 & AST Purity):** Because `test_ast_dependency_purity_zero_floats_and_zero_wall_clock_calls` forbids importing `sqlite3` anywhere inside `backtesting/`, `backtesting/accounting/` uses an append-safe streaming JSONL / `.jsonl.gz` journal (`AccountingEventJournal`) built strictly on Phase 10.3's `StoredRecordEnvelope`, canonical `Decimal`/UTC serialization, atomic staged writes (`tempfile` + `Path.replace`), and SHA-256 line checksums (`market_data.historical.serialization`), rather than inventing a bespoke persistence format or violating AST isolation.

---

## 2. Package Architecture & Module Layout (`backtesting/accounting/`)

| Module | Primary Symbols & Responsibilities |
| :--- | :--- |
| `backtesting/accounting/enums.py` | `LotMatchingMethod`, `OverClosePolicy`, `LotStatus`, `CashEntryKind`, `MarkPriceBasis`, `MarkFreshnessStatus`, `MissingMarkPolicy`, `PhysicalExpirySettlementMode`, `SettlementOutcomeKind`, `MarginModelKind`, `MarginBreachState`, `MarginBreachPolicy`, `ReconciliationSeverity`, `ReconciliationPairKind`, `AccountingEventKind`. |
| `backtesting/accounting/exceptions.py` | `AccountingError(BacktestError)`, `AccountingValidationError`, `AccountingResourceLimitError`, `AccountingInvariantError`, `LotMatchingError`, `InsufficientCashOrMarginError`, `SettlementError`, `ReconciliationMismatchError`, `AccountingPersistenceError`. |
| `backtesting/accounting/_common.py` | Resource caps (`MAX_LEDGER_RECORDS = 100_000`, `MAX_OPEN_LOTS = 10_000`, `MAX_ACCOUNTING_POSITIONS = 1_000`, `MAX_MARK_POINTS = 50_000`, `MAX_MARGIN_SCHEDULES = 250`, `MAX_RECONCILIATION_FINDINGS = 5_000`), isolated 64-digit `ROUND_HALF_EVEN` Decimal context (`Inexact=False`, `FloatOperation=False`, `InvalidOperation=True`, `Overflow=True`, `DivisionByZero=True`), `quantize_paise()`, and canonical SHA-256 hashing. |
| `backtesting/accounting/models.py` | Immutable Pydantic v2 models (`extra="forbid"`, deep-frozen mappings with `@field_serializer`): `OrderFillLedgerEntry`, `OpenTradeLot`, `TradeLedgerEntry`, `PositionSnapshot`, `CashLedgerEntry`, `CollateralMovementEntry`, `MarginScheduleConfig`, `MarginRequirementSnapshot`, `AccountRiskSnapshot`, `EquityCurvePoint`, `ExpirySettlementRecord`, `ReconciliationFinding`, `ReconciliationReport`, `AccountingSnapshot`, `AccountingJournalEvent`. |
| `backtesting/accounting/lots.py` | Deterministic FIFO & explicit `SPECIFIC_LOT` lot-matching engine handling long opens/closes, short opens/closes, partial closes, multi-lot consumption, exact zero-drift fee allocation, position reversals (`SPLIT_INTO_REVERSAL`), strict over-close blocking (`REJECT_OVERCLOSE`), contract/multiplier isolation, and reverse/undo guardrails. |
| `backtesting/accounting/valuation.py` | Causal, non-fabricating mark-to-market engine consuming `CausalDataView` quotes, EOD settlement prices, stale carry bounds, or `core.pricing` / `core.greeks` theoretical evaluations while preserving `MarkPriceBasis` & `MarkFreshnessStatus`. |
| `backtesting/accounting/margin.py` | Effective-dated `VersionedMarginScheduleRegistry` & `MarginEngine`: clearly labeled assumed/research short-option margin, defined-risk spread cap, optional Phase 9 stress-scenario margin hook, collateral blocking/release rules, utilization tracking, and breach state machine (`NORMAL`..`BANKRUPT_STOP_OUT`) + deterministic breach actions. |
| `backtesting/accounting/settlement.py` | Idempotent options expiry & settlement engine invoking `core.payoff.calculate_contract_expiry_payoff`, handling `CASH` exercise/assignment (with exercise STT via Phase 10.5 `VersionedFeeSchedule`) and `PHYSICAL` expiry (`AUTO_SQUARE_OFF_PRE_EXPIRY` & `PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT`), rejecting missing settlement inputs honestly as `UNSETTLED_MISSING_PRICE`. |
| `backtesting/accounting/ledgers.py` | Four logically independent ledger stores (`OrderFillLedger`, `TradeLedger`, `PositionLedger`, `CashMarginLedger`) plus coordinated `FourLedgerAccountant` orchestrator and `to_core_portfolio()` adapter. |
| `backtesting/accounting/reconciliation.py` | Independent cross-ledger verifier computing `ReconciliationReport` across all 6 pairs (`FILL_TO_TRADE`, `TRADE_TO_POSITION`, `POSITION_TO_CASH`, `CASH_TO_FEE`, `MARGIN_TO_POSITION`, `EXPIRY_TO_POSITION`) without silently repairing mismatches. |
| `backtesting/accounting/persistence.py` | Append-safe JSONL / `.jsonl.gz` `AccountingEventJournal` using Phase 10.3 `StoredRecordEnvelope` + SHA-256 verification and idempotent crash-safe replay recovery (`replay_accounting_events()`). |
| `backtesting/accounting/__init__.py` & `backtesting/__init__.py` | Clean package re-exports preserving all Phase 10.4–10.5 exports identically. |

---

## 3. Four-Ledger Architecture & Accounting Conventions

### 3.1 Strict Separation of Responsibilities
1. **`OrderFillLedger`:** Append-only history indexed by unique `order_id` & `fill_id`. Processes Phase 10.5 `ExecutionReport`s idempotently via `fill_id` and terminal status transitions; blocks duplicate fills, overfills (`sum(filled) > requested`), missing fee schedule references, and post-expiry fills.
2. **`TradeLedger`:** Consumes accepted fills through `LotMatcher` (`FIFO` default or `SPECIFIC_LOT`), producing immutable `TradeLedgerEntry` records (`OPEN`, `CLOSE`, `REVERSAL_OPEN`, `EXPIRY_SETTLEMENT`) with exact gross P&L, allocated entry/exit fees, and net realized P&L.
3. **`PositionLedger`:** Maintains per-contract holdings reconciled strictly from active lots and trades: signed `net_quantity` (`+` long, `-` short, `0` flat), `long_quantity`, `short_quantity`, average entry price of open lots, realized P&L totals, latest causal MTM mark (`mark_price`, `mark_basis`, `mark_freshness`), unrealized P&L, contract expiration date, and `PortfolioPositionStatus`.
4. **`CashMarginLedger`:** Separates **Cash movements** (`CashBalance = OpeningCash + sum(cash_delta)`) from **Collateral reservations** (`BlockedCollateral = sum(collateral_delta)`, `AvailableCash = CashBalance - BlockedCollateral`). Unrealized MTM changes affect `Equity = CashBalance + PositionMarketValue`, **never** `CashBalance`.

### 3.2 Cash vs. Equity Conservation Identities
- Buying `q` contracts at `P` with multiplier `m` and fee `F`:
  - `cash_delta_premium = -(P * m * q)`, `cash_delta_fee = -F`.
  - Opening MTM value at `P` is `+(P * m * q)`. Immediate equity delta $= -F$.
- Selling `q` contracts at `P` with multiplier `m` and fee `F`:
  - `cash_delta_premium = +(P * m * q)`, `cash_delta_fee = -F`.
  - Opening short liability MTM value at `P` is `-(P * m * q)`. Immediate equity delta $= -F$.
- Across every bar $t$:
  $$\text{CashBalance}_t \equiv \text{InitialDeposit} + \text{NetDepositsWithdrawals}_t + \text{NetFunding}_t + \text{OptionCashFlows}_t - \text{TotalFeesCharged}_t$$
  $$\text{TotalEquity}_t \equiv \text{CashBalance}_t + \sum_c \text{MarketValue}_{c, t} \equiv \text{InitialDeposit} + \text{NetDepositsWithdrawals}_t + \text{NetFunding}_t + \text{RealizedGrossPnL}_t + \text{UnrealizedGrossPnL}_t - \text{TotalFeesCharged}_t$$

---

## 4. Exact FIFO Lot Matching & Zero-Drift Fee Allocation

When matching an exit fill `(qty_exit, exit_price, exit_fee)` against open FIFO lots (ordered strictly by `(opened_at_utc, lot_sequence)`):
- Compatibility gate: only lots matching identical `canonical_instrument_id`, `currency`, `contract_multiplier`, and opposite `side` (`BUY` vs `SELL`) can match. Mismatched lots raise `LotMatchingError`.
- Proportional residual conservation for a lot with `(rem_qty, rem_entry_fee)`:
  - If consuming `m_qty == rem_qty`: `entry_fee_alloc = rem_entry_fee` (exact zero leftover!).
  - If consuming `m_qty < rem_qty`: `entry_fee_alloc = quantize_paise((rem_entry_fee * m_qty) / rem_qty)` and updated `lot.remaining_entry_fee = rem_entry_fee - entry_fee_alloc`.
  - Across multiple lots closed by one fill (`total_exit_qty`), close fees similarly track running remainder (`rem_close_fee`) so the final closed chunk or reversal opening lot receives the exact complement `exit_fee - allocated_so_far`.
  - **Mathematical Guarantee:** $\sum \text{entry\_fee\_alloc} + \sum \text{rem\_entry\_fee} \equiv \sum \text{fill\_fees}$ to 0 rounding drift.
- **Position Reversal & Over-Closing:** If `exit_qty > total_open_qty`:
  - `OverClosePolicy.REJECT_OVERCLOSE`: raises `LotMatchingError` atomically without mutating state.
  - `OverClosePolicy.SPLIT_INTO_REVERSAL`: matches all `total_open_qty` first, then opens a fresh opposite-direction `OpenTradeLot` for `exit_qty - total_open_qty` carrying the remaining complement of `exit_fee`.

---

## 5. Valuation, Margin & Expiry Settlement Rules

### 5.1 Non-Fabricating Valuation Cascade (`valuation.py`)
1. `OBSERVED_MID` / `OBSERVED_BID_ASK_CONSERVATIVE` from causally visible two-sided `HistoricalOptionQuote` (`available_at_utc <= clock_utc`).
2. `EXCHANGE_SETTLEMENT` from official `closing_settlement_price`.
3. `LAST_OBSERVED_CARRIED` up to configurable `max_staleness_seconds` (`STALE_WITHIN_TOLERANCE`).
4. `THEORETICAL_BSM` via `core.pricing.calculate_bsm_contract_price` (with optional `core.greeks.calculate_bsm_contract_greeks`) strictly from explicit causal spot, rate, and volatility inputs.
5. `ESTIMATED_MARK` (explicit opt-in bar close). Missing marks trigger `MissingMarkPolicy` (`FAIL_STRICT`, `CARRY_STALE_FLAGGED`, or `EXCLUDE_UNVALUED_POSITION`).

### 5.2 Versioned Margin Engine & Risk States (`margin.py`)
- Effective-dated `VersionedMarginScheduleRegistry` prevents overlaps; schedules explicitly flag `is_assumed_research_model=True` so simplified research short-notional formulas are never misrepresented as official NSE SPAN+Exposure rules.
- Short uncovered option formula per lot:
  $$\text{Margin}_i = \max\Big(S \cdot p_{\text{init}} - \text{OTM}_i,\; S \cdot p_{\text{floor}}\Big) \cdot m \cdot q$$
  where $\text{OTM}_{\text{call}} = \max(K - S, 0)$, $\text{OTM}_{\text{put}} = \max(S - K, 0)$, and maintenance $= \text{Initial} \cdot \frac{p_{\text{maint}}}{p_{\text{init}}}$. Long options require `0` collateral block beyond cash premium paid. Spread groups with explicit max loss use `min(naked_sum, max_loss)` under `DEFINED_RISK_SPREAD_CAP`; optional Phase 9 stress scenario integration takes explicit `stress_loss_override` / `PortfolioStressResult`.
- Risk States & Policies: `NORMAL`, `WARNING`, `BREACH`, `RESTRICTED`, `LIQUIDATION_REQUIRED`, `BANKRUPT_STOP_OUT` (`equity <= 0`). Breaches enforce configured policies (`LOG_DEFICIT_ONLY`, `RESTRICT_NEW_POSITIONS`, `AUTO_LIQUIDATE_NEXT_BAR`, `BANKRUPT_STOP_OUT_HALT`).

### 5.3 Options Expiry & Physical Settlement (`settlement.py`)
- Expiry settlements require explicit `contract.expiration_date`, causal settlement spot (`> 0`), and settlement policy; missing spot records produce explicit `UNSETTLED_MISSING_PRICE` obligations without closing the obligation artificially.
- **Cash Settlement (`SettlementType.CASH`):** Calls `core.payoff.calculate_contract_expiry_payoff` and records `EXERCISED` (`LONG` ITM) / `ASSIGNED` (`SHORT` ITM) / `EXPIRED` (`OTM/ATM`), applying optional statutory exercise STT (`VersionedFeeSchedule`, `FeeChargeBasis.OPTION_EXERCISE_SETTLEMENT`).
- **Physical Settlement (`SettlementType.PHYSICAL`):**
  - `AUTO_SQUARE_OFF_PRE_EXPIRY`: routes closing fill via Phase 10.5 `HistoricalExecutionSimulator` prior to cutoff.
  - `PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT`: books ITM delivery cash equivalence at T+1 auction liquidation spot minus configured delivery fees cleanly inside the Cash Ledger while closing option exposure to `0` (`Phase 10.1` pure-options `core/` preservation).
- **Idempotency:** Every settled contract locks under deterministic key `(canonical_instrument_id, expiration_date)`; re-invoking settlement returns the prior record without duplicate cash/trade entries, and expired contracts reject subsequent trading fills.

---

## 6. Verification & Reconciliation Strategy

1. Unit & invariant tests for each of the four ledgers independently.
2. Exact hand-calculated financial oracles (multi-lot FIFO, 1/3 partial close fee remainder conservation, position reversal, short-option equity neutrality, buy/sell/exercise fee reconciliation, OTM/ITM cash & physical expiry).
3. Cross-ledger independent reconciliation verifying all 6 pairs and deliberate corruption / mismatch detection.
4. Adversarial tests: duplicate fill IDs, fee double-charging, negative/impossible cash or over-closing, wrong multiplier, post-expiry fill, stale/missing marks, future settlement lookahead (`available_at_utc > clock_utc`), margin breaches & insolvency stop-out, interrupted journal crash recovery, and dirty caller Decimal context traps.

# OptionsLab — Backtesting Engine & Portfolio Accounting Architecture

**Phase:** 10.1 (Design Only — Zero Production Code)  
**Baseline:** `master` @ `581efd94442d5ae66573fd99e547e1cae129d15c`  
**Scope:** Subsystem Boundaries, Hybrid Event-Driven Architecture, Deterministic Ordering, Lifecycle & Ledger Accounting, Resource Limits & Paper-Trading Compatibility

---

## 1. Subsystem Boundary & Phase 1–9 Preservation

Per Section 4 & Section 10 invariants, Phase 10 builds around—never inside—the completed pure-`Decimal` quantitative foundation (`core/`):

```mermaid
flowchart TD
    subgraph Existing["Protected Phases 1-9 Core (UNMODIFIED pure-Decimal + Pydantic v2)"]
        PAY["core/payoff.py & core/strategy_payoff.py (Expiry Settlement & Leg Flows)"]
        PRICE["core/pricing.py & core/greeks.py & core/volatility.py"]
        RISK["core/portfolio_risk.py & core/covariance.py (Portfolio Valuation, VaR/ES, Attribution, Stress)"]
        MOD["core/models/* (OptionContract, OptionPosition, Strategy, Portfolio, MarketQuote)"]
    end

    subgraph HistoricalData["Historical Data Subsystem (market_data/historical/)"]
        HPROT["protocols.py (HistoricalMarketDataSource causal interface)"]
        HMOD["models.py (HistoricalInstrumentVersion, HistoricalOptionChainSnapshot, CorporateActionEvent)"]
        HSTORE["store.py (Read-only Parquet/SQLite snapshot store + SHA-256 verification)"]
        HPROV["providers/ (Bhavcopy normalizer, recorded snapshots, MockHistoricalDataProvider)"]
    end

    subgraph BacktestingEngine["Backtesting & Validation Subsystem (backtesting/)"]
        CLK["clock.py & events.py (Deterministic Causal EventQueue)"]
        SIM["execution.py & fees.py (ExecutionSimulator, Depth Walk, Multi-Leg & VersionedFeeSchedule)"]
        ACCT["accounting.py & margin.py (Cash, Position, Trade, Order/Fill Ledgers + Expiry/Margin)"]
        RUN["engine.py & strategy_api.py (BacktestEngine + CausalContext)"]
        EVAL["performance.py & walk_forward.py (Metrics, OOS Walk-Forward, DSR/FDR)"]
        RVAL["risk_backtest.py (Kupiec, Christoffersen, Acerbi-Szekely Z1/Z2, Clean PnL)"]
    end

    BacktestingEngine --> Existing
    BacktestingEngine --> HistoricalData
    HistoricalData --> MOD
    HistoricalData --> PAY
```

### Dependency & Numerical Boundary Rules
1. **`core/` Remains Unmodified & Self-Contained:** Existing Phases 1–9 engines (`core/payoff.py`, `core/strategy_payoff.py`, `core/pricing.py`, `core/greeks.py`, `core/volatility.py`, `core/risk.py`, `core/scenario.py`, `core/covariance.py`, `core/portfolio_risk.py`) are consumed as deterministic libraries. No `backtesting`, historical file I/O, database, or statistical test dependency is imported into `core/`.
2. **Reuse Without Bypass:**
   - Option expiry intrinsic payoffs at contract settlement MUST invoke `core.payoff.calculate_contract_expiry_payoff`.
   - Mark-to-market theoretical pricing, implied volatility, Greeks, and multi-asset portfolio valuation / VaR / ES forecasts MUST invoke `core.pricing`, `core.volatility`, `core.greeks`, `core.portfolio_risk.value_portfolio`, and `calculate_portfolio_*_var_es`—never duplicating separate BSM/VaR formulas.
3. **Pure-`Decimal` Ledger & Fill Boundary:** All ledgers, cash balances, fill prices, transaction charges, multipliers, realized/unrealized P&L, equity curves, and drawdowns inside `backtesting/` execute strictly in isolated `Decimal` contexts (`ROUND_HALF_EVEN`), completely free of `float` arithmetic. Any downstream `SciPy`/`NumPy` statistical p-value or stationary bootstrap adapter (if approved in Stage 10.7/10.9) converts cleanly at the statistical boundary per `ADR-003`.

---

## 2. Selected Architecture: Hybrid Event-Driven Execution + Scheduled Bar Valuation

### Architecture Comparison & Rationale

| Architecture Candidate | Description | Assessment for Options Portfolios |
| :--- | :--- | :--- |
| **Pure Bar-Driven / Vectorized Matrix** | Evaluates all trades synchronously on fixed daily/minute close arrays | **Unsuitable:** Cannot represent asynchronous multi-leg sequential fills, intraday stop-loss triggers alongside daily mark schedules, expiry settlements mid-session, corporate action adjustments prior to open, margin breaches, or varying contract strike universes across time. |
| **Pure L3 Tick-by-Tick Replay** | Processes every single order-book add/modify/cancel message | **Disproportionate & Unavailable:** NSE multi-year L3 full order-book tick history is multi-terabyte and unavailable to retail/most institutional stacks without paid exchange feeds; pure `Decimal` execution over billions of order messages would violate bounded runtime budgets. |
| **Selected: Hybrid Event-Driven Core with Discrete Snapshot/Bar Market Feeds** | Causal priority queue processes discrete market snapshots/bars (`1m`/`5m`/`15m`/`1d` option chains & spot bars), scheduled calendar events (`EXPIRY_SETTLEMENT`, `CORPORATE_ACTION`, `VALUATION_MARK`), and granular strategy/execution events (`STRATEGY_SIGNAL`, `ORDER_SUBMIT`, `ORDER_FILL`) | **Optimal:** Enforces strict causal time ordering (`available_at_utc <= clock`), handles multi-leg timing/partial fills/legging cleanly, triggers expiry & corporate-action transitions deterministically, supports both EOD Bhavcopy (`SILVER`) and 1-minute/snapshot (`GOLD`) datasets identically, and shares the exact event interface required for future Paper Trading. |

---

## 3. Event Lifecycle, Deterministic Priority Ordering & State Transitions

### 3.1 Canonical Event Priority Ordering
When multiple events share identical `event_timestamp_utc`, deterministic reproducibility requires strict lexicographic ordering by `(event_timestamp_utc, priority_rank, sequence_id)` (never relying on heap insertion instability or dict iteration order):

| Priority Rank | `BacktestEventKind` | Deterministic Semantic Role |
| :---: | :--- | :--- |
| `10` | `CALENDAR_PRE_OPEN` | Loads exchange holiday status & freezes active contract lifecycle for session |
| `20` | `CORPORATE_ACTION` | Converts open positions on ex-date into adjusted strike/multiplier revisions + cash-in-lieu before market open |
| `30` | `MARKET_OPEN` | Transitions trading session gate to `REGULAR` |
| `40` | `MARKET_DATA_TICK` / `UNDERLYING_BAR` / `OPTION_CHAIN_SNAPSHOT` | Updates read-only visible market state **only** if `available_at_utc <= event_timestamp_utc` |
| `50` | `MARGIN_OR_RISK_CHECK` | Recomputes portfolio MTM margin requirement on updated quotes; flags maintenance margin calls |
| `60` | `ORDER_FILL` / `ORDER_PARTIAL_FILL` / `ORDER_REJECT` | Executes pending queued orders whose `eligible_exec_utc <= event_timestamp_utc`, mutating Ledgers atomically |
| `70` | `STRATEGY_SIGNAL` | Invokes deterministic `StrategyLogic.on_market_event(causal_view)` emitting read-only `OrderIntent`s (`exec_utc = now + latency`) |
| `80` | `MARKET_CLOSE` | Ends regular continuous trading; cancels unfilled `DAY` orders |
| `90` | `EXPIRY_SETTLEMENT` | Executes at expiry cutoff: settles `CASH` options via Phase 2 payoff or triggers `PHYSICAL` delivery/auto-close + statutory Exercise STT |
| `95` | `VALUATION_MARK` | Appends immutable daily/bar mark-to-market snapshot (`EquityCurvePoint`) using non-fabricated MTM cascade |
| `100` | `RISK_FORECAST_AUDIT` | Emits Phase 8/9 VaR/ES forecast (snapshot frozen at mark time) for out-of-sample Model Validation matching against $t + h$ frozen realized loss |

### 3.2 Lookahead, Survivorship & Selection Bias Controls
1. **`CausalDataView` Proxy:** Strategy callbacks **never** receive raw `HistoricalMarketDataSource` handles or full series objects; they receive a read-only `CausalDataView` bound to `clock_utc`, exposing only bars/snapshots with `available_at_utc <= clock_utc`.
2. **Causal Instrument Visibility:** At `clock_utc`, contracts with `effective_from_utc > clock_utc` are invisible; expired contracts (`expiration_date < clock_date_ist`) remain queryable for accounting/audit only and blocked from new opening orders.
3. **EOD Close Availability Delay & Causal Execution Mode:** Daily Bhavcopy closing settlement prices and post-close VWAP indexes carry `available_at_utc` *after* continuous close (`>= 15:30 IST`), preventing intra-day 15:20 orders from observing the 15:30 settlement close. EOD-only datasets mandate an explicit `CausalExecutionLagMode`: default `NEXT_SESSION_OPEN_CAUSAL` (signals generated from Day $t$ EOD execute at Day $t+1$ open/first bar) vs explicit opt-in `SAME_CLOSE_RESEARCH_APPROXIMATION` emitting a mandatory `INTRABAR_CLOSE_LOOKAHEAD_APPROXIMATION` warning.

---

## 4. Order, Strategy & Portfolio Accounting Architecture

### 4.1 Four Immutable Append-Only Ledgers
To prevent mutating state or double-counting premiums, costs, and equity, `backtesting/` separates accounting into four append-only ledgers:

1. **Order & Fill Ledger (`OrderRecord` / `FillRecord`):**
   - States: `CREATED` → `SUBMITTED` → (`PARTIALLY_FILLED` | `FILLED` | `CANCELLED` | `REJECTED` | `EXPIRED`).
   - Captures `parent_package_id`, `leg_index`, `contract_version_id`, `side` (`BUY` / `SELL`), `intended_action` (`OPEN` / `CLOSE` / `ADJUST` / `UNWIND_LEGGED`), `signal_timestamp_utc`, `exec_timestamp_utc`, `requested_qty`, `filled_qty`, `fill_price_per_unit`, `quote_grade`, `provenance_flag`, and complete `TransactionCostBreakdown`.
2. **Trade & Lot-Matching Ledger (`TradeLot` / `ClosedTradeRecord`):**
   - Tracks tax-lot entries cleanly by `(contract_version_id, portfolio_strategy_id | standalone)`. Supports deterministic `FIFO` (default for Indian derivatives tax/accounting consistency) or `SPECIFIC_STRATEGY_LEG_ID` lot matching on partial closes without partial-unwind drift on parent `PortfolioStrategy`.
   - Computes exact **Realized Trading P&L**:
     - Closing a `LONG` lot (`qty` bought at $p_{\text{open}}$, sold at $p_{\text{close}}$): `(p_close - p_open) * multiplier * qty` (gross), explicitly paired with cumulative allocated open + close transaction charges to report **Net Realized P&L**.
     - Closing a `SHORT` lot (`qty` sold at $p_{\text{open}}$, bought back at $p_{\text{close}}$): `(p_open - p_close) * multiplier * qty` (gross), less charges.
3. **Position Ledger (`PositionStateSnapshot`):**
   - Maintains net open lots per contract/strategy (`PortfolioPositionStatus`: `OPEN`, transitioning to `EXPIRED`, `EXERCISED`, `ASSIGNED`, or `CLOSED`).
   - **Canonical Compatibility Adapter:** Projects active open lots cleanly into existing immutable `core.models.portfolio.Portfolio` (`PortfolioPosition`, `PortfolioStrategy`, `PortfolioCashBalance`) via a read-only `to_core_portfolio(as_of_utc)` snapshot builder—**without feeding `OptionPosition.net_initial_cash_flow` twice into `PortfolioCashBalance`** (`Phase 9.1 A2-L01` rule).
4. **Cash & Margin Ledger (`CashLedgerEntry`):**
   - Append-only signed cash movements with explicit `CashEntryKind`:
     `INITIAL_CAPITAL_DEPOSIT`, `CAPITAL_WITHDRAWAL`, `OPTION_PREMIUM_PAID`, `OPTION_PREMIUM_RECEIVED`, `TRANSACTION_FEE_AND_TAX`, `EXPIRY_CASH_SETTLEMENT`, `PHYSICAL_DELIVERY_DEBIT_OR_CREDIT`, `CORPORATE_ACTION_CASH_IN_LIEU`, `MARGIN_INTEREST_OR_FUNDING`.
   - Exact **Cash Conservation Identity**:
     $$\text{Cash}_{t} = \text{Cash}_{0} + \sum_{k \le t} \Delta \text{Cash}_k$$

### 4.2 Handling Option Premiums, Short Liabilities, Expiry & NSE Physical Delivery
- **Short Option Equity Neutrality:** Selling 1 option contract at premium $P = 100$ with $m=50$ ($\text{gross} = 5{,}000$) and fees $c = 20$:
  - `Cash` changes by $+5{,}000 - 20 = +4{,}980$.
  - `Options_MTM_Value` changes by $-5{,}000$ (short liability marked at entry ask/bid/mid cascade).
  - Net `Total Equity` $= \text{Cash} + \text{Options\_MTM\_Value}$ changes by exact $-20$ (`-fees`). Cash inflows from short sales **never** appear as instantaneous profit!
- **Mark-to-Market Valuation Cascade (`ValuationMarkPolicy`):** For computing `EquityCurvePoint` only (never execution fills!), option marks follow configurable non-fabricated priority:
  1. Observed two-sided `mid_price` (`(bid + ask) / 2` when `GOLD`/`SILVER` two-sided).
  2. Official exchange `closing_settlement_price` (EOD settlement mark).
  3. Last observed `mid_price` forward-carried **only** up to `max_staleness_seconds`, tagged `STALE_MARK`, OR BSM model price marked from aligned OTM/ATM IV surface (`THEORETICAL_BS_MARK`, strictly flagged). If none qualifies, mark raises valuation gap diagnostic rather than assuming `0`.
- **Expiry, Exercise & Assignment (`NSE CASH` vs `NSE PHYSICAL`):**
  - At `EXPIRY_SETTLEMENT`, `SettlementSpot` ($S_T$) settles European contracts via `core.payoff.calculate_contract_expiry_payoff`.
  - OTM/ATM contracts ($I = 0$) expire worthless (`PortfolioPositionStatus.EXPIRED`, closing MTM liability/asset to `0`, realizing net entry cash flow minus entry charges).
  - **ITM Index Options (`SettlementType.CASH`):** Cash settles $d \cdot I \cdot m \cdot q$; `LONG` ITM incurs statutory **Exercise STT** parameterized in `VersionedFeeSchedule` (`EXERCISED`). `SHORT` ITM incurs `ASSIGNED` cash debit.
  - **ITM Stock Options (`SettlementType.PHYSICAL` — NSE Stock F&O):** Policy configurable between:
    1. `AUTO_SQUARE_OFF_PRE_EXPIRY` *(Recommended Realistic Filter for Cash-Only Strategies)*: Force-closes stock option lots $T_{\text{cutoff}}$ minutes (e.g., 30–60 min) before final expiry close via `ExecutionSimulator`, avoiding physical stock delivery obligations & heavy SEBI staggered physical-delivery margin escalations.
    2. `PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT`: Simulates physical exercise assignment conversion into temporary T+1 equity delivery exposure liquidated deterministically at the next session's opening/VWAP equity auction back into `CashBalance` (applying equity delivery brokerage, delivery STT, stamp duty, and T+1 opening execution slippage) so `core.models.portfolio.Portfolio` (pure options + cash) remains 100% unmodified without needing persistent stock inventory models in `core/`.

### 4.3 Capital, Margin Utilization & Zero-Credit-Trap Denominator
- **Margin Model Abstraction (`MarginCalculator` Protocol):** Separate from payoff math, models NSE **SPAN + Exposure** approximation:
  - *Defined-Risk Spreads / Long-Only:* Exact max-loss width (`calculate_strategy_max_loss` via `core.strategy_payoff`) + net spread margin.
  - *Short Uncovered / Portfolio Book:* Conservative tiered initial + maintenance percentage margin on spot notional (`spot * mult * qty`) + OTM adjustment floor, parameterized via versioned `MarginSchedule` (plus optional SEBI pre-expiry physical-delivery margin escalation steps for physical stock F&O).
- **Equity & Return Conservation Invariants (Reconciled Every Bar & Final Close):**
  $$\text{TotalEquity}_t \equiv \text{CashBalance}_t + \sum_{p \in \text{Open}} \text{MTM}_p(t)$$
  $$\text{TotalEquity}_t - \text{InitialDeposit}_0 - \text{NetExternalFlows}_t \equiv \text{CumulativeRealizedGrossPnL}_t + \text{TotalUnrealizedGrossPnL}_t - \text{CumulativeFeesAndTaxes}_t$$
  - Capital Utilization $\% = \text{MarginUsed}_t / \text{TotalEquity}_t$. Returns are normalized strictly against **Committed Capital / Initial Equity** (or `max(InitialEquity, PeakMarginRequirement)`), **never** divided by net option credit received (`signed_premium_cash_flow > 0`).
  - **Account Ruin / Stop-Out Guard ($E_t \le 0$):** If adverse option moves drive `TotalEquity_t <= 0`, `MarginBreachPolicy` triggers `BANKRUPT_STOP_OUT`, halting new openings, liquidating open books on the next tradable bar, and preserving exact negative/zero equity bounds (`Sharpe/Sortino` marked `ACCOUNT_RUIN_REACHED` instead of dividing by $\le 0$ equity). For active margin shortfalls ($0 < \text{FreeMargin}$, below maintenance), configurable `MARGIN_BREACH_ACTION` emits `LOG_DEFICIT_ONLY` or schedules `AUTO_LIQUIDATE_NEXT_BAR` across the spread.

---

## 5. Security, Reproducibility, Resource Limits & Future Paper Trading

### 5.1 Cryptographic Provenance & `BacktestRunManifest`
Every completed backtest emits an immutable run manifest containing:
- `run_id: UUID`, `executed_at_utc: datetime`
- `strategy_config_hash: str`, `execution_policy_hash: str`, `fee_schedule_hash: str`, `margin_schedule_hash: str` (all canonical SHA-256 over deterministic sorted JSON)
- `dataset_id: str`, `dataset_checksum_sha256: str`
- `rng_seed: int` (for deterministic Monte Carlo VaR steps inside backtests; event execution itself is seedless and deterministic!)
- `code_git_commit: str`, `optionslab_version: str`, `python_version: str`
- Structured redacted audit log stream (`config.logging_config.redact_sensitive_text`).

### 5.2 Resource Limits (`backtesting/` Safety Caps)
To prevent unbounded datasets or combinatorial option loops from exhausting memory/CPU:
- `MAX_BACKTEST_TRADING_DAYS: int = 7_500` (~30 years daily)
- `MAX_BACKTEST_EVENTS: int = 5_000_000`
- `MAX_OPEN_POSITIONS_SIMULTANEOUS: int = 1_000` (matching `MAX_PORTFOLIO_POSITIONS`)
- `MAX_ORDERS_PER_RUN: int = 250_000`
- `MAX_CHAIN_CONTRACTS_PER_SNAPSHOT: int = 2_500` (filtered per underlying/expiry window)
- Streaming snapshot generator iteration: only current + active trailing window bars remain resident in memory rather than loading an entire multi-year 1-minute option-chain archive into RAM at once.

### 5.3 Future Paper-Trading Compatibility Boundary (Not Implemented Now)
Designing Phase 10 around an abstract `MarketEventStream` + `ExecutionGateway` protocol guarantees seamless forward migration to paper trading:
- **Backtest Mode:** `MarketEventStream` replays `HistoricalMarketDataSource` snapshots; `ExecutionGateway` routes `OrderIntent` to `ExecutionSimulator`.
- **Future Paper-Trading Mode:** `MarketEventStream` wraps Phase 7.4.6 `WebSocketMarketDataStreamer` (`StreamTickEvent`) + live REST snapshots; `ExecutionGateway` routes `OrderIntent` to a paper-fill simulator tracking live bid/ask depth — while reusing **100% identical** `StrategyLogic`, `CausalDataView`, `Order/Fill/Position/Cash/Trade Ledgers`, and risk-limit checks without rewriting core accounting.

### 5.4 Read-Only Storage Strategy (`HistoricalSnapshotStore`)
Following existing `pyproject.toml` constraints (zero `pyarrow`, `duckdb`, or `sqlalchemy` dependencies installed today), persistence and snapshot storage stay strictly outside `core/` behind a `HistoricalSnapshotStore` protocol:
- **Zero-Dependency Baseline Adapter (Stage 10.3):** Compressed JSONL manifests + standard-library SQLite (`sqlite3` outside `core/`) indexed by `(underlying_asset_id, observation_timestamp_utc, available_at_utc)` with SHA-256 integrity checks.
- **Optional Future Columnar Adapter:** If high-frequency multi-year 1-minute option chains are later introduced, an optional Parquet (`pyarrow`/`duckdb`) backend can implement the identical `HistoricalSnapshotStore` protocol without altering simulation or validation logic.

---

## 6. Phase 10.3 Implemented Storage, Serialization & Offline Replay Architecture

Stage 10.3 implements zero-dependency durable persistence, ingestion orchestration, and deterministic snapshot verification strictly outside `core/`:

1. **Pure-Stdlib Dual Storage Backends (`SQLiteHistoricalStore`, `JsonlHistoricalStore`):**
   - `SQLiteHistoricalStore` (`sqlite_store.py`, `SQLITE_SCHEMA_VERSION = 1`): Parameterized SQLite storage using explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK` transactions (individually executed DDL migrations without implicit `executescript()` commits), integer epoch-microsecond B-tree indexes (`obs_ts_us`, `quote_ts_us`, `avail_ts_us`, `eff_from_us`), `schema_migrations` version verification, `PRAGMA foreign_keys = ON`, `PRAGMA integrity_check`, and per-row SHA-256 verification. `sqlite3` usage is isolated solely to `sqlite_store.py` (enforced by AST tests).
   - `JsonlHistoricalStore` (`jsonl_store.py`, `JSONL_SCHEMA_VERSION = "1.0.0"`): Append-safe `.jsonl` and `.jsonl.gz` streaming envelopes using staged temp files with `Path.replace()`, bounded line reads (`MAX_JSONL_LINE_BYTES`), and configurable strict vs. diagnostic corrupt-line reporting (`fail_on_corrupt_read` / `verify_integrity()`).
   - **Canonical Serialization Parity (`serialization.py`):** Both stores persist payloads via `serialize_canonical_payload()` matching `compute_canonical_content_sha256()`, ensuring trailing-zero `Decimal` normalization and datetime UTC ISO representations round-trip cleanly with zero integrity drift.
2. **Causal Ingestion Pipeline (`providers.py`, `bhavcopy.py`, `ingestion.py`):**
   - `MockHistoricalDataProvider` supports paginated queries (`cursor`, `MAX_PROVIDER_PAGE_SIZE = 5_000`) and explicit failure injection (`HistoricalProviderError`).
   - `parse_nse_bhavcopy_file` / `parse_nse_bhavcopy_text` ingest `.csv`, `.csv.gz`, and single-CSV `.zip` NSE F&O Legacy and UDiFF Bhavcopy files under strict archive bounds without fabricating bid/ask/IV.
   - `HistoricalIngestionCoordinator` executes paginated retrieval or Bhavcopy parsing, routes through Phase 10.2 `validate_option_quote_batch`, applies `IngestionPolicyConfig` (`min_grade_to_persist`, `conflict_policy`, `persist_partial_valid_rows`), and emits structured `IngestionReport` diagnostics.
3. **Immutable Dataset Snapshots (`snapshot.py`):**
   - `create_dataset_snapshot()` and `verify_dataset_snapshot()` hash canonical sorted selection criteria, quality policy hash, and sorted `(record_type, record_key, content_sha256)` entries to detect post-snapshot additions (`added_record_keys`), deletions (`missing_record_keys`), or payload tampering (`modified_record_keys`).

---

## 7. Phase 10.4 Implemented Deterministic Event Engine, Clock & CausalDataView (`backtesting/events/`)

Phase 10.4 establishes the pure-Decimal, zero-float deterministic offline replay foundation strictly outside `core/`:

1. **Event Ordering & Tie-Breaking (`models.py`, `queue.py`, `enums.py`):**
   - `SimulationEvent` enforces immutable metadata, deep-frozen `MappingProxyType` payloads (rejecting any binary `float`, naive `datetime`, control characters, or payloads exceeding `MAX_EVENT_PAYLOAD_BYTES = 65_536`), and `available_at_utc <= event_timestamp_utc` causality.
   - `DeterministicEventQueue` orders strictly by `(event_timestamp_utc, priority_rank, sequence_id)` using the Phase 10.1 priority tiers (`10 CALENDAR_PRE_OPEN` .. `100 RISK_FORECAST_AUDIT`). Strict `sequence_id` uniqueness (`SequenceCollisionError`) guarantees heap tie-breaking never uses Python object IDs, memory order, hash order, or wall-clock time.
   - Explicit configurable `DuplicateEventPolicy` (`REJECT` -> `DuplicateEventError`; `SKIP` -> skip & record) and `PastEventPolicy` (`REJECT` -> `ClockRegressionError`; `CLASSIFY_STALE_EVENT` -> record as `CLASSIFIED_STALE_PAST` without out-of-order execution). `push_batch()` validates the entire batch atomically before mutating queue state.
2. **Monotonic UTC Simulation Clock (`clock.py`):**
   - `SimulationClock` initializes strictly with an explicit timezone-aware `start_utc` (zero `datetime.now()` calls). `advance_to()` allows equal-timestamp advancement across priority tiers and raises `ClockRegressionError` on backward movement; `reset()` restores `start_utc`, `advance_count = 0`, and `dispatch_count = 0`.
3. **Query-Boundary `CausalDataView` (`causal_view.py`, `market_data/historical/`):**
   - Dynamically bound to `SimulationClock` without exposing a public `.repository` handle. All market-data and snapshot queries pass `clock_utc` into `HistoricalQueryFilter` at the SQLite/JSONL repository query boundary (`available_at_utc <= clock_utc`), rejecting future `start_utc`, `end_utc`, or `as_of_utc > clock_utc` via `CausalLeakageError` and clamping bounded `lookback_seconds <= MAX_LOOKBACK_WINDOW_SECONDS` (`10 * 366 * 86_400`) to `1970-01-01T00:00:00+00:00`.
   - Metadata queries (`get_instrument_versions`, `get_option_contracts`) enforce **both** half-open effective validity `[effective_from_utc, effective_to_utc)` and publication availability `available_at_utc <= clock_utc` (plus `listed_at_utc <= clock_utc` for contracts) directly inside `SQLiteHistoricalStore` (SQL `WHERE` on indexed `eff_from_us`, `eff_to_us`, `avail_ts_us`, `listed_at_us`, with automatic v1 column upgrade) and `JsonlHistoricalStore`. Quality grades (`GOLD`/`SILVER`/`BRONZE`) and provenance are preserved without silent upgrades.
4. **Offline Replay Coordinator & Bounds (`replay.py`, `_common.py`):**
   - `ReplayCoordinator.run()` enforces `MAX_EVENT_QUEUE_SIZE = 100_000`, `MAX_EVENT_BATCH_SIZE = 25_000`, `MAX_REPLAY_EVENTS = 250_000`, `MAX_CAUSAL_QUERY_LIMIT = 25_000`, canonically sorts incoming events by `ordering_key` before enqueueing (preserving trace permutation invariance across duplicate-skip and stale-past modes), blocks re-entrant invocation (`ReentrantDispatchError`) and accidental double dispatch (`ReplayError`), wraps handler errors cleanly in `EventDispatchError`, stops clock advancement cleanly at `ReplayConfig.end_utc` (`SKIPPED_BEYOND_END`), and emits a canonical `ReplayTrace` + `trace_sha256`.
   - **Honest Limitation:** `CausalDataView` guarantees causal isolation strictly with respect to recorded timestamps (`available_at_utc`, `[effective_from_utc, effective_to_utc)`, `listed_at_utc`); look-ahead leakage cannot be claimed impossible if upstream vendor records contain inaccurate availability timestamps or external consumer code injects future data outside `CausalDataView`.

---

## 8. Phase 10.5 Implemented Execution Engine & Versioned Fees (`backtesting/execution/`)

Phase 10.5 layers realistic historical order simulation directly atop `CausalDataView` and `SimulationEvent` without introducing execution or accounting dependencies into `core/`:

1. **Execution Simulation Boundary:** `HistoricalExecutionSimulator` accepts `OrderRequest`, `CancelOrderRequest`, `ExecutionPolicyConfig`, optional `HistoricalExchangeCalendar`, and `VersionedFeeScheduleRegistry` / explicit `VersionedFeeSchedule`, returning immutable `ExecutionReport` summaries and `ORDER_FILL` / `ORDER_PARTIAL_FILL` / `ORDER_REJECT` `SimulationEvent`s. Portfolio cash balances, margin ledgers, FIFO tax lots, and mark-to-market equity curves remain explicitly deferred to Phase 10.6.
2. **Contract Multipliers & Freeze Slicing:** Point-in-time `HistoricalOptionContract` records retrieved via `CausalDataView` govern `tick_size`, `contract_multiplier`, active/expired lifecycle status, currency consistency, and per-order `freeze_quantity` (`REJECT_ABOVE_FREEZE` vs sequential `SLICE_INTO_CHILD_ORDERS` with shared-quote consumption accounting).
3. **Pure-Decimal Isolation:** `isolated_execution_decimal_context()` uses `prec = 64`, `ROUND_HALF_EVEN`, and explicit trap resets (`Inexact=False`, `FloatOperation=False`, `InvalidOperation=True`, `Overflow=True`, `DivisionByZero=True`) so external caller Decimal traps never leak into pricing, tick rounding, or statutory fee quantization.

---

## 9. Phase 10.6 Implemented Four-Ledger Accounting, Margin & Settlement (`backtesting/accounting/`)

Phase 10.6 builds the deterministic, pure-`Decimal`, append-only accounting engine atop Phase 10.5 `ExecutionReport`s without touching `core/`:

1. **Four Orthogonal Ledgers (`ledgers.py`, `lots.py`):**
   - `OrderFillLedger`: Append-only record of order requests, partial/complete fill quantities, execution report SHA-256 digests, and per-fill transaction costs, with duplicate `fill_id` and overfill guards.
   - `TradeLedger` (`FIFOLotMatcher`): Tracks `OPEN`, `CLOSE`, `REVERSAL_OPEN`, and `EXPIRY_SETTLEMENT` transitions under `LotMatchingMethod.FIFO` and `SPECIFIC_LOT`, with exact residual-absorbing fee allocation (`sum(allocated) == original_fee` to 0 error) and explicit `SPLIT_INTO_REVERSAL` vs `REJECT_OVERCLOSE` semantics.
   - `PositionLedger`: Reconciles contract holdings (`long_quantity`, `short_quantity`, `net_quantity`), weighted average entry cost basis, lifecycle states (`OPEN`, `CLOSED`, `EXPIRED`, `EXERCISED`, `ASSIGNED`), realized P&L, and unrealized P&L directly from open lots and causal marks.
   - `CashMarginLedger`: Strictly isolates realized cash movements (`cash_balance`) from non-cash blocked collateral (`blocked_collateral`, never mutating cash on margin reserves or unrealized MTM) and tracks external deposits/withdrawals, financing accruals, and cumulative fees.
2. **Causal Non-Fabricating Valuation (`valuation.py`):** `evaluate_position_mark()` resolves point-in-time option marks via `CausalDataView` in strict fallback order (`OBSERVED_BID_ASK_CONSERVATIVE` / `OBSERVED_MID` -> `EXCHANGE_SETTLEMENT` -> stale carried mark within `max_staleness_seconds` -> optional `THEORETICAL_BSM` via `core.pricing`/`core.greeks` -> optional `ESTIMATED_MARK` OHLCV close -> explicit `UNAVAILABLE`/`MISSING` with `mark_price=None`).
3. **Versioned Research Margin & Breach Engine (`margin.py`):** `VersionedMarginScheduleRegistry`, `compute_margin_requirement()`, and `classify_account_risk_state()` apply effective-dated short-option margin formulas (explicitly flagged `is_assumed_research_model`), non-overlapping `spread_groups` caps, optional Phase 9 worst-case stress loss floors, and escalating states (`NORMAL`, `WARNING`, `BREACH`, `RESTRICTED`, `LIQUIDATION_REQUIRED`, `BANKRUPT_STOP_OUT`) supporting `RESTRICT_NEW_POSITIONS` and deterministic `AUTO_LIQUIDATE_NEXT_BAR`.
4. **Idempotent Expiry & Settlement (`settlement.py`):** Enforces causal settlement dates (`settle_utc.date() >= expiration_date`), settlement-spot availability (`spot_available_at_utc <= settle_utc`), `CASH` exercise/assignment/worthless expiry via `core.payoff`, exercise STT via `VersionedFeeSchedule`, `PHYSICAL` settlement (`PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT` & `AUTO_SQUARE_OFF_PRE_EXPIRY`), and `UNSETTLED_MISSING_PRICE` recovery when settlement spots are missing.
5. **Six-Pair Reconciler, Persistence & Phase 9 Adapter (`reconciliation.py`, `persistence.py`):** `reconcile_four_ledgers()` verifies `FILL_TO_TRADE`, `TRADE_TO_POSITION`, `POSITION_TO_CASH`, `CASH_TO_FEE`, `MARGIN_TO_POSITION`, and `EXPIRY_TO_POSITION`. `AccountingEventJournal` persists schema-versioned `.jsonl` / `.jsonl.gz` streams with SHA-256 tamper verification (`replay_journal_file`), and `FourLedgerAccountant.to_core_portfolio()` projects active holdings into Phase 9 `Portfolio` without double-counting `net_initial_cash_flow`.

---

## 10. Phase 10.7 Implemented Subsystem (`backtesting/analytics/`)

Implemented strictly outside `core/` in isolated 64-digit `Decimal` contexts with zero binary `float` literals, zero wall-clock `datetime.now()` calls, and bounded container/string guards:

1. **Cash-Flow-Aware Returns & MWR / IRR (`returns.py`):** Computes sub-period investment gains excluding external deposits/withdrawals under `TIME_PROPORTIONAL_MODIFIED_DIETZ`, `END_OF_PERIOD`, and `START_OF_PERIOD` flow timing conventions, compounds external-flow-neutral TWR wealth indices, solves bracketed/safeguarded Newton MWR/IRR over `(-99.9%, +99900%]`, and suppresses annualization upon `< 90` calendar days, `< 30` observations, irregular spacing, or account ruin (`total_equity <= 0`).
2. **External-Flow-Neutral Drawdowns (`drawdown.py`):** Evaluates peak-to-trough depth, monetary drawdown, time-to-trough, recovery durations, ongoing underwater episodes, and trailing window drawdowns on flow-neutral wealth indices so capital infusions never conceal investment losses.
3. **Trade Statistics & Risk-Adjusted Ratios (`metrics.py`):** Reconciles gross/net P&L, transaction fees, open-lot allocated fees, and expiry outcomes from `AccountingSnapshot` under `LOT_CLOSE_CYCLE` or `FILL_CLOSE_EVENT`; computes volatility, downside deviation, Sharpe, Sortino (minimum negative-deviation gate), Calmar (`>= 365` calendar day gate), Fisher-Pearson sample skewness/excess kurtosis (`NON_GAUSSIAN_OPTIONS_SKEW`), margin collateral utilization, and empirical 95%/99% VaR/ES via `core.risk.compute_empirical_var_es`. Missing/undefined quantities return explicit `MetricAvailabilityStatus` entries (`value=None, reason=...`) instead of fabricated zeros.
4. **Execution-Friction Sweeps (`sweeps.py`):** `run_execution_friction_sweep()` deterministically re-simulates orders across scenarios in `HistoricalExecutionSimulator` + `FourLedgerAccountant` + `reconcile_four_ledgers(strict=True)` via fresh `CausalDataView` clocks positioned at each scenario's causal latency-adjusted execution timestamp; `run_cost_stress_sweep_approximation()` scales existing fee/slippage charges when order-book replay is absent and explicitly rejects depth/fallback policy overrides.
5. **Causal Benchmark Comparison & Canonical Reporting (`benchmark.py`, `reporting.py`):** `compare_against_benchmark()` enforces `available_at_utc <= cutoff_utc` without forward-filling missing data under `EXACT_TIMESTAMP`, `EXACT_WITHIN_BACKWARD_TOLERANCE`, or `TRADING_DATE_END_OF_DAY`, computing active returns, tracking error, information ratio, OLS beta, Jensen alpha, and relative drawdowns. `generate_performance_report()` emits canonical SHA-256 checksummed JSON envelopes verified for schema version, integrity hash, path safety, and byte size on reload.

---

## 11. Phase 10.8 Purged Walk-Forward Validation, Embargo & Holdout Subsystem (`backtesting/validation/`)

Implemented strictly outside `core/` in isolated 64-digit `Decimal` contexts with zero `float` literals, zero `random` imports (deterministic SHA-256 integer PRNG), zero `datetime.now()` calls, and explicit resource bounds:

1. **Temporal Domain Models & Information Intervals (`models.py`, `enums.py`, `exceptions.py`):** `TemporalObservation` tracks observation, signal, decision, entry, exit, and `label_available_at_utc` timestamps alongside explicit `InformationInterval` and multi-leg `leg_intervals`, normalizing timezone-aware datetimes to UTC and rejecting naive or prematurely truncated outcome spans.
2. **Deterministic Chronological Folds & Purging/Embargo (`folds.py`, `purging.py`):** `generate_walk_forward_folds()` constructs 2-way and 3-way `ROLLING` and `EXPANDING` walk-forward folds strictly respecting `holdout_start_utc` quarantine. `apply_purging_and_embargo()` applies configurable `INCLUSIVE_ENDPOINTS` vs `HALF_OPEN` interval intersection checks (`intervals_overlap()`), purges overlapping training and validation outcome intervals prior to future-label checks, and enforces explicit `FIXED_DURATION` or `OBSERVATION_COUNT` post-evaluation embargoes (`compute_embargo_excluded_ids()`), logging every `FoldExclusionRecord`.
3. **Controlled Selection, Nested Validation & Process-Level Holdout Governance (`selection.py`, `holdout.py`):** `run_controlled_parameter_selection()` blocks `TEST` / `LOCKED_HOLDOUT` access and repeated validation reuse; `run_nested_walk_forward_selection()` separates inner purged selection from single-pass outer OOS evaluation. `HoldoutRegistry` enforces process-level single-shot locking (`LOCKED -> EVALUATED / INVALIDATED`) with SHA-256 audit receipts, explicitly disclosing process-level rather than OS/cryptographic isolation boundaries.
4. **Leakage Diagnostics, Statistical Controls & Integrated OOS Reporting (`leakage.py`, `statistics.py`, `reporting.py`):** `detect_validation_leakage()` audits duplicate IDs, interval overlaps, future label leakage, preprocessing fits (`PreprocessingFitRecord`), benchmark leaks, repeated validation/holdout access, and `CausalDataView` clock cutoffs. `statistics.py` provides pure-Decimal `compute_deflated_sharpe_ratio()`, `compute_benjamini_hochberg_fdr()`, and `compute_block_bootstrap_ci()`. `reporting.py` stitches non-overlapping OOS period returns through Phase 10.7 engines while preserving all fold summaries and canonical SHA-256 persistence.

---

## 12. Phase 10.9 Empirical VaR & Expected Shortfall Validation Subsystem (`backtesting/risk_validation/`)

Implemented cleanly outside `core/` in isolated 64-digit `Decimal` contexts with zero `float` literals, zero external statistical libraries (`numpy`/`scipy`), deterministic SHA-256 bootstrap resampling, and full AST purity compliance:

1. **Contracts, Sign Conventions & Causal Alignment (`enums.py`, `exceptions.py`, `models.py`, `alignment.py`):** Enforces positive-loss semantics (`L_t = -PnL_t`, `ES >= VaR`), `CausalDataView` boundary checks, duplicate/currency/basis rejection (`HYPOTHETICAL_CLEAN` vs `ACTUAL_DIRTY`), overlapping-horizon detection (`REJECT_OVERLAPPING`, `DEDUPLICATE_NON_OVERLAPPING`, `ALLOW_WITH_DEPENDENCE_WARNING`), and native adapters from Phase 8 (`VarEsResult`, `MonteCarloRiskResult`) and Phase 9 (`PortfolioRiskRunResult`).
2. **VaR Calibration & Independence Suite (`var_tests.py`):** Evaluates Kupiec POF (`LR_uc`), Christoffersen Markov Independence (`LR_ind`), Conditional Coverage (`LR_cc`), Wilson score & exact binomial CIs, generalized cumulative-binomial Basel Traffic Light classification (`GREEN`/`YELLOW`/`RED`), breach cluster durations, rolling breach rates, and proper quantile tick loss.
3. **Expected Shortfall & Tail Severity Suite (`es_tests.py`):** Evaluates McNeil–Frey standardized tail exceedance residuals, Acerbi–Székely conditional $Z_1$ and unconditional $Z_2$ tests with centered studentized SHA-256 bootstrap p-values, non-positive ES residual fallbacks, and breach severity ratios.
4. **Multi-Horizon Evaluation, Walk-Forward Pooling, Comparison & Persistence (`evaluation.py`, `reporting.py`):** Evaluates multiple confidence tiers (`90%..99.5%`) and horizons, pools deduplicated non-overlapping OOS pairs across Phase 10.8 folds with BH/BY FDR control, ranks competing risk models on identical realized-loss calendars without rewarding artificial zero-breach inflation, and persists SHA-256 integrity-verified JSON reports via `validate_safe_file_path`.

---

## 13. Phase 10.10 End-to-End Integration & Real-Market-Data Readiness Boundary

Verified in `tests/integration/test_phase10_backtesting_integration.py`:
- **Unified Package Interface:** `market_data.historical` (domain, calendars, SQLite/JSONL stores, Bhavcopy parser) feeds `backtesting` (`events`, `execution`, `accounting`, `analytics`, `validation`, `risk_validation`) with strict dependency direction (`backtesting` -> `market_data.historical`, `core`; zero back-edges into `core/`).
- **Verified Phase 9 Boundary:** `FourLedgerAccountant.to_core_portfolio()` hands off open contracts and post-trade cash into Phase 9 `Portfolio` / `value_portfolio()` without double-counting option initial premiums or fees.
- **Synthetic vs. Real-Market Disclosure:** All automated Phase 10 integration and statistical tests verify structural, accounting, causal, and mathematical correctness strictly on deterministic synthetic fixtures and sample CSVs; historical multi-year NSE L1 tick archives and empirical production strategy validation require ingesting real historical data.

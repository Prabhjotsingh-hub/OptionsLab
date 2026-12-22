# OptionsLab — Phase 10.5 Historical Execution Simulator & Versioned Fee Schedule Design Report

**Baseline Commit:** `4631f3f90e98d25a0f2feeebfd3323fbd60d0870` (`master == origin/main`, clean working tree)  
**Verified Static Baseline Checks:** `ruff check .` passed, `ruff format --check .` (`181 files`) passed, `mypy .` passed, `mypy --strict .` (`151 source files`) passed, `mypy --strict backtesting` (`10 source files`) passed; `pytest -q --cov=core --cov=market_data --cov=backtesting` passed (`902 passed`, `88%` total branch coverage).  
**Scope:** Deterministic pure-`Decimal` historical execution simulation (`backtesting/execution/`), versioned effective-dated fee schedules, causal market quote/OHLCV/EOD Bhavcopy handling, order lifecycle state machine, freeze-quantity slicing, liquidity/slippage/impact modeling, multi-leg package/sequential/independent execution, and Phase 10.4 event emission. Excludes portfolio cash/margin ledgers, FIFO tax lots, and mark-to-market equity accounting (deferred to Phase 10.6).

---

## 1. Entry Audit & Dependency Boundaries

Inspection of `backtesting/events/`, `market_data/historical/`, `core/models/strategy.py`, `core/validators.py`, and `docs/EXECUTION_MODEL.md` confirmed:

1. **Strict `core/` Preservation:** `core/` remains completely unmodified and independent of `backtesting/` (`ADR-003` pure-`Decimal` boundary).
2. **AST Purity Requirements:** Existing Phase 10.4 verification enforces zero binary `float` literals, zero `datetime.now()` wall-clock calls, zero `random` imports, and zero network/database/dataframe libraries (`httpx`, `websockets`, `requests`, `sqlite3`, `numpy`, `scipy`, `pandas`) across every module under `backtesting/**/*.py`.
3. **Pydantic v2 Deep-Immutability Invariant:** Mapping fields inside frozen Pydantic v2 models must be recursively frozen inside `@model_validator(mode="after")` using `MappingProxyType`, because Pydantic's field coercion copies `Mapping` inputs into mutable dicts between `mode="before"` and model initialization.
4. **Phase 10.4 Causal Integration:** `HistoricalExecutionSimulator` consumes market data exclusively through `CausalDataView` (`get_option_quotes`, `get_price_bars`, `get_option_contracts`, `get_instrument_versions`), verifying `available_at_utc <= check_utc` and emitting immutable `SimulationEvent` records (`ORDER_FILL`, `ORDER_PARTIAL_FILL`, `ORDER_REJECT`) conforming to canonical JSON + SHA-256 rules.

---

## 2. Package Architecture & Module Layout (`backtesting/execution/`)

| Module | Primary Symbols & Responsibilities |
| :--- | :--- |
| `backtesting/execution/enums.py` | `OrderSide`, `OrderType`, `TimeInForce`, `OrderStatus`, `OrderPositionIntent`, `OrderRejectionReason`, `CancelFillRacePolicy`, `LiquiditySourceKind`, `ExecutionQuoteBasis`, `ExecutionProvenanceFlag`, `FallbackQuoteMode`, `FreezeQuantityPolicy`, `DepthOverflowPolicy`, `OHLCVAmbiguousLimitPolicy`, `MultiLegExecutionMode`, `SequentialLegOrdering`, `SimultaneousFillPolicy`, `UnhedgedExposureStatus`, `FeeChargeBasis`, `BrokeragePricingKind`, `ChargeRoundingRule`, `StatutoryFeeComponentStatus`. |
| `backtesting/execution/exceptions.py` | `ExecutionError(BacktestError)`, `ExecutionValidationError(BacktestValidationError, ExecutionError)`, `ExecutionResourceLimitError(BacktestResourceLimitError, ExecutionError)`, `OrderStateTransitionError(ExecutionError)`, `ExecutionCausalityError(CausalLeakageError, ExecutionError)`, `ExecutionPricingError(ExecutionError)`, `FeeScheduleError(ExecutionError)`, `MultiLegExecutionError(ExecutionError)`. |
| `backtesting/execution/_common.py` | Explicit resource caps (`MAX_ORDERS_PER_PACKAGE = 16`, `MAX_FILLS_PER_ORDER = 500`, `MAX_CHILD_SLICES_PER_ORDER = 250`, `MAX_ORDER_EVENTS_IN_LEDGER = 5_000`, `MAX_FEE_SCHEDULES_IN_REGISTRY = 250`, `MAX_SENSITIVITY_MULTIPLIERS = 16`), isolated `Decimal` context (`prec = 1_020`, `ROUND_HALF_EVEN`), `tick_size` conservative rounding helpers, charge rounding helpers, and canonical digest/freezing utilities. |
| `backtesting/execution/models.py` | Frozen `LatencyModelConfig`, `SlippageAndImpactConfig`, `ExecutionPolicyConfig`, `OrderRequest`, `CancelOrderRequest`, `OrderLifecycleEvent`, `LiquidityEvaluation`, `FillPricingBreakdown`, `FrictionSensitivityPoint`, `FillRecord`, `OrderStateSnapshot`, `ExecutionReport`. |
| `backtesting/execution/fees.py` | Immutable `VersionedFeeSchedule`, `VersionedFeeScheduleRegistry` (non-overlapping `[effective_from_date, effective_to_date]` lookups), `TransactionCostBreakdown`, and `calculate_transaction_costs()` with zero hardcoded statutory tax rates. |
| `backtesting/execution/liquidity.py` | Pure-`Decimal` liquidity evaluator strictly classifying `OBSERVED_L1_SIZE`, `ESTIMATED_VOLUME_PARTICIPATION`, `ASSUMED_FALLBACK_CAP`, and `UNAVAILABLE`; prevents treating EOD Bhavcopy (`bid=None`, `ask=None`, `bid_size=None`, `ask_size=None`) as L1 order-book depth. |
| `backtesting/execution/pricing.py` | Spread-crossing anchor resolution (`BUY -> ask`, `SELL -> bid`), limit marketability, ambiguous OHLCV bar handling, EOD synthetic-spread fallback gating, one-sided book rejection/haircut, latency + depth-impact decomposition, conservative trader-adverse `tick_size` rounding, and `[1x, 1.5x, 2x, 3x]` friction sensitivity calculation. |
| `backtesting/execution/lifecycle.py` | Deterministic finite state machine `ExecutionOrderTracker` enforcing legal transitions, monotonic timestamps, no duplicate `fill_id`s, no overfilling, no fills after cancel/expiry/rejection, IOC/FOK/DAY/GTC expiry semantics, and explicit simultaneous cancel-vs-fill race resolution. |
| `backtesting/execution/simulator.py` | `HistoricalExecutionSimulator` orchestrating causal lookup via `CausalDataView`, optional `HistoricalExchangeCalendar` session checks, contract lifecycle/freeze-quantity handling (`REJECT_ABOVE_FREEZE` vs `SLICE_INTO_CHILD_ORDERS`), single/multi-bar partial fill sweeps, fee calculation, and Phase 10.4 `SimulationEvent` generation. |
| `backtesting/execution/multileg.py` | `MultiLegOrderPackageRequest`, `LegExecutionOutcome`, `UnhedgedExposureRecord`, `MultiLegExecutionResult`, and `execute_multileg_package()` supporting `SIMULTANEOUS_PACKAGE`, `SEQUENTIAL_LEG` (`LONG_HEDGE_FIRST` default), and `INDEPENDENT_LEG` modes (plus convenience builder from `core.models.strategy.Strategy`). |
| `backtesting/execution/reporting.py` | Deterministic `ExecutionAuditSummary` and canonical JSON / summary reporting utilities with SHA-256 verification. |
| `backtesting/execution/__init__.py` & `backtesting/__init__.py` | Clean package-level re-exports preserving all existing Phase 10.4 exports cleanly. |

---

## 3. Order Lifecycle State Machine & Cancel/Fill Race Semantics

### 3.1 Valid Transitions
```text
CREATED -> SUBMITTED -> ACCEPTED -> PARTIALLY_FILLED -> FILLED
                                 \-> FILLED
                                 \-> CANCEL_PENDING -> CANCELLED
                                 \-> CANCELLED
                                 \-> EXPIRED
                                 \-> REJECTED
PARTIALLY_FILLED -> CANCEL_PENDING -> CANCELLED (preserves partial filled_quantity!)
PARTIALLY_FILLED -> CANCELLED
PARTIALLY_FILLED -> EXPIRED
CREATED / SUBMITTED -> CANCELLED | EXPIRED | REJECTED
```

Terminal states: `FILLED`, `CANCELLED`, `EXPIRED`, `REJECTED`. Once terminal, any fill, cancel, or non-idempotent transition raises `OrderStateTransitionError`.

### 3.2 Monotonic Latency Timeline
For every `OrderRequest`:
$$t_{\text{decision}} \le t_{\text{submitted}} \le t_{\text{accepted}} \le t_{\text{eligible\_exec}}$$
where:
- $t_{\text{submitted}} = t_{\text{decision}} + \Delta_{\text{submission\_ms}}$
- $t_{\text{accepted}} = t_{\text{submitted}} + \Delta_{\text{acceptance\_ms}}$
- $t_{\text{eligible\_exec}} = t_{\text{accepted}} + \Delta_{\text{execution\_delay\_ms}}$

No market quote or bar may be used before `t_eligible_exec`, and every quote/bar/contract used at `check_utc` must obey `available_at_utc <= check_utc <= clock.current_utc`.

### 3.3 Simultaneous Cancel-vs-Fill Race Resolution
When `CancelOrderRequest` has `effective_cancel_utc = requested_at_utc + cancel_latency_ms`:
- If `effective_cancel_utc < check_utc`: order is `CANCELLED` strictly **before** evaluation at `check_utc`; zero fill is permitted (`ORDER_CANCELLED`).
- If `effective_cancel_utc > check_utc`: cancel is not yet effective (`CANCEL_PENDING` if already requested by `check_utc`), so fill at `check_utc` may execute up to remaining quantity; any remaining unfilled quantity after a partial fill becomes `CANCELLED` at `effective_cancel_utc`.
- If `effective_cancel_utc == check_utc` (**simultaneous race**): resolved deterministically via `ExecutionPolicyConfig.cancel_fill_race_policy`:
  - `CancelFillRacePolicy.CANCEL_WINS` *(default conservative)*: cancellation supersedes execution at `check_utc`; order transitions to `CANCELLED` with zero fill at `check_utc`.
  - `CancelFillRacePolicy.FILL_IF_ELIGIBLE`: fill at `check_utc` executes first if eligible (`check_utc >= eligible_exec`); any residual quantity immediately transitions to `CANCELLED`.

---

## 4. Historical Pricing, Liquidity Provenance & Tick-Size Mathematics

### 4.1 Liquidity Classification (`liquidity.py`)
Every fill explicitly classifies its available quantity source:
1. **`OBSERVED_L1_SIZE`:** From `GOLD` two-sided observed `HistoricalOptionQuote` where `ask_size > 0` (`BUY`) or `bid_size > 0` (`SELL`). EOD Bhavcopy (`DataOrigin.EXCHANGE_SETTLEMENT`) NEVER produces `OBSERVED_L1_SIZE`.
2. **`ESTIMATED_VOLUME_PARTICIPATION`:** Allowed only when `policy.allow_estimated_liquidity=True` and observed bar/quote `volume > 0`, bounded strictly by `volume * max_volume_participation_ratio`. Note: volume participation is scaled conservatively and never treated as guaranteed L1 queue depth.
3. **`ASSUMED_FALLBACK_CAP`:** Allowed only when `policy.allow_assumed_liquidity=True` AND fallback mode permits depthless two-sided quotes or EOD settlement fallback, bounded strictly by `fallback_max_contracts_per_bar`.
4. **`UNAVAILABLE`:** Rejects or holds unfilled when no observed/permitted liquidity basis exists.

Note on NSE contract quantities vs unit counts: Option `OrderRequest.quantity` represents contract units directly (consistent with `HistoricalOptionQuote.bid_size`/`ask_size` and option contracts in `core.models.strategy`), while gross notional multiplies `fill_price * contract_multiplier * filled_quantity`. All unit-level `tick_size` alignment checks `price % tick_size == 0` strictly in isolated `Decimal`.

### 4.2 Anchor Selection, Slippage & Conservative Tick Rounding
- **Observed Two-Sided Quote:**
  - `BUY`: anchor $= \text{ask}$
  - `SELL`: anchor $= \text{bid}$
  - Additional missing-depth penalty when `bid_size`/`ask_size` is absent (`missing_depth_slippage_bps / 10_000 * mid_price`).
- **One-Sided Book Protection:** If `SELL` encounters `bid is None` and `ask > 0`, default policy **rejects** (`ONE_SIDED_BOOK_REJECTION`) rather than filling at `ask`, `mid`, or `last_price`. Explicit research override `allow_one_sided_sell_haircut=True` prices conservatively at `max(tick_size, one_sided_sell_haircut_ratio * ask)` tagged `ONE_SIDED_HAIRCUT_FILL`.
- **EOD Settlement (`DataOrigin.EXCHANGE_SETTLEMENT`) Handling:** Default `STRICT_OBSERVED_ONLY` **rejects** EOD Bhavcopy (`EOD_SETTLEMENT_NOT_L1`). Under explicit `ALLOW_SYNTHETIC_SPREAD_FALLBACK`, half-spread $= \max(\text{eod\_min\_spread\_ticks} \cdot \text{tick}, \text{ref} \cdot \text{eod\_fallback\_half\_spread\_bps} / 10{,}000)$ is added for `BUY` or subtracted for `SELL`, flagged `FALLBACK_SYNTHETIC_SPREAD_USED`.
- **OHLCV Bar Limit Ambiguity:** When matching a `LIMIT` order against a `HistoricalPriceBar` (`ALLOW_OHLCV_BAR_CONSERVATIVE`):
  - **BUY LIMIT (`limit_price`):**
    - If `limit_price < bar.low`: unmarketable -> no fill (`NON_MARKETABLE_LIMIT`).
    - If `bar.low <= limit_price < bar.high`: intraday path through `[open, high, low, close]` after arrival/queue cannot be reconstructed cleanly without tick data -> **ambiguous limit**: under default `CONSERVATIVE_REJECT` rejects (`OHLCV_AMBIGUOUS_LIMIT`); under `PESSIMISTIC_TOUCH_FILL` fills at `limit_price` flagged `OHLCV_BAR_CONSERVATIVE_FILL` + warning.
    - If `limit_price >= bar.high`: crosses entire bar high -> fills at `min(limit_price, rounded_up(bar.high + slippage))`!
  - **SELL LIMIT (`limit_price`):**
    - If `limit_price > bar.high`: unmarketable -> no fill.
    - If `bar.low < limit_price <= bar.high`: ambiguous -> `CONSERVATIVE_REJECT` by default; `PESSIMISTIC_TOUCH_FILL` fills at `limit_price` if enabled.
    - If `limit_price <= bar.low`: crosses entire bar low -> fills at `max(limit_price, max(tick_size, rounded_down(bar.low - slippage)))`.
  - **BUY MARKET / SELL MARKET on OHLCV:** Conservative worse-envelope anchor (`bar.high` for BUY, `bar.low` for SELL).
- **Slippage & Depth Impact:**
  - $\Delta_{\text{latency}} = \text{anchor} \cdot \frac{\text{latency\_slippage\_bps}}{10{,}000}$
  - If volume participation $r = q_{\text{fill}} / V_{\text{bar}}$ applies and $q_{\text{fill}} > q_{\text{L1}}$ (or no L1 depth exists):
    $$\Delta_{\text{impact}} = \text{anchor} \cdot \left(\frac{\text{base\_overflow\_bps}}{10{,}000} \cdot \mathbf{1}_{\text{overflow}} + k_{\text{impact}} \cdot \sigma \cdot r^{\eta}\right)$$
  - **Limit Price Respect After Slippage:** A `LIMIT` order **never** fills worse than `limit_price`: if modeled `rounded_fill_price > limit_price` (for BUY) or `rounded_fill_price < limit_price` (for SELL), either cap/reject under strict limit protection (`NON_MARKETABLE_LIMIT`: modeled adverse cost breached limit!). Specifically: a BUY limit cannot cross above `limit_price`, nor a SELL limit below `limit_price`.
- **Trader-Adverse Tick Rounding:**
  - BUY: $\lceil \text{raw\_price} / \text{tick} \rceil \cdot \text{tick}$ (exact ceiling in `Decimal`: `ROUND_CEILING` on `raw_price / tick`)
  - SELL: $\max(\text{tick},\; \lfloor \text{raw\_price} / \text{tick} \rfloor \cdot \text{tick})$ (exact floor in `Decimal`: `ROUND_FLOOR` on `raw_price / tick`)

---

## 5. Multi-Leg Package Execution Semantics (`multileg.py`)

Three explicit modes share clean per-leg causal validation without duplicating ledger code:
1. **`SIMULTANEOUS_PACKAGE`:**
   - Resolves executable capacity per leg against causal quotes at identical `exec_utc`.
   - `ALL_OR_NONE`: computes exact integer package scale $k = \lfloor \text{target\_qty}_i / \text{unit\_ratio}_i \rfloor$; requires full requested quantity on every leg; if any leg cannot fill 100%, **zero legs fill** and package returns `REJECTED` (`ALL_OR_NONE_UNSATISFIED`) with zero unhedged exposure.
   - `COMMON_RATIO_PRO_RATA`: computes $s = \min_i \lfloor \text{avail\_qty}_i / \text{unit\_ratio}_i \rfloor$ using exact GCD-normalized leg ratios! Every leg fills exact integer ratio multiples $s \cdot \text{unit\_ratio}_i$ so spread delta/wing proportions remain unbroken (or rejects cleanly if $s = 0$). Residual unexecuted package ratio is flagged clearly.
2. **`SEQUENTIAL_LEG`:**
   - Sorts legs deterministically via `SequentialLegOrdering` (`LONG_HEDGE_FIRST` default: BUY legs before SELL legs, tie-break `leg_index`).
   - Evaluates leg $j$ at $t_{\text{base}} + j \cdot \Delta_{\text{inter\_leg\_ms}}$ strictly causally (`available_at_utc <= t_j <= clock.current_utc`).
   - Records exact cumulative fills per leg plus `UnhedgedExposureRecord` (`LEGGING_GAP_UNHEDGED`) whenever earlier leg(s) filled and any subsequent leg failed or partially filled.
3. **`INDEPENDENT_LEG`:**
   - Evaluates each leg independently against market liquidity without ratio scaling or inter-leg abort, emitting explicit ratio mismatch and `PARTIAL_PACKAGE_UNHEDGED` / `ALL_LEGS_UNFILLED` exposure metrics.

---

## 6. Versioned Fee Schedule Model (`fees.py`)

- Zero statutory Indian rates are hardcoded in code defaults.
- Every rate field is explicitly parameterized with effective dates `[effective_from_date, effective_to_date]` and `authoritative_source_references` (e.g., citing Finance Act / NSE circular / Indian Stamp Act identifiers configured by the user).
- Statutory separation:
  - **STT (Trade Sell):** applied strictly when `side == SELL` and `fee_basis == OPTION_TURNOVER_TRADE` (`0` / exempt on `BUY`).
  - **STT (Exercise Settlement):** applied strictly when `fee_basis == OPTION_EXERCISE_SETTLEMENT` and `side == BUY` (exercising holder of ITM option; configured settlement base passed explicitly).
  - **Stamp Duty:** applied strictly when `side == BUY` (`0` / exempt on `SELL`).
  - **GST:** applied strictly to taxable service charges (`brokerage + exchange_txn + clearing + sebi + ipft`), never to STT or Stamp Duty.
  - Missing/`None` component rates become `StatutoryFeeComponentStatus.UNCONFIGURED_UNAVAILABLE` (recorded transparently rather than silently substituted), or raise `FeeScheduleError` when `strict_require_all_components=True`.

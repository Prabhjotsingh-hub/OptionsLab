# OptionsLab — Backtesting Execution Simulator & Transaction-Cost Model

**Phase:** 10.1–10.10 (Specification & Implemented Execution Architecture)
**Baseline Anchor:** `581efd94442d5ae66573fd99e547e1cae129d15c` -> Closed at Phase 10.10
**Scope:** Order Execution Semantics, Liquidity/Depth Constraints, Multi-Leg Legging Risk & Parameterized Indian Derivatives Charges

---

## 1. Execution Model Invariants & Non-Assumptions

A strategy backtest that fills at `last_price`, `mid_price`, `close`, or Black-Scholes `theoretical_price` systematically overstates options returns—frequently converting losing mean-reversion or spread strategies into illusory profit centers. This specification mandates five non-negotiable rules:

1. **No Naive Mid/LTP/Close/Theoretical Fills:** Simulated fills never default to mid-price, LTP, candle close, or BSM theoretical value as costless instantaneous execution. Cross-spread crossing (`BUY -> ask`, `SELL -> bid`) is the optimistic baseline **only** when depth suffices; otherwise market impact / slippage or partial fill applies.
2. **Conservative Spread & Depth Enforcement:** Execution capacity is bounded by visible depth (`ask_size` for buyer, `bid_size` for seller) and bar/snapshot volume participation caps. Excess demand splits into partial fills, walks a modeled depth impact schedule, or fails (`REJECTED` / `PARTIAL_FILL`).
3. **Lot-Size & Tick-Size Realism:** Quantities on NSE derivatives must validate as exact integer multiples of `HistoricalInstrumentVersion.multiplier` (when expressed in underlying units) or integer contract counts (`quantity >= 1`, integer contracts unless explicit OTC override), and fill prices round conservatively against the trader to exact `tick_size` increments (buyer rounds up, seller rounds down).
4. **No Hardcoded Statutory Tax Rates:** Indian statutory levies (STT, SEBI fees, stamp duty, exchange clearing charges, GST) change via Finance Acts and SEBI/NSE circulars. All charges live inside versioned, effective-dated `VersionedFeeSchedule` configurations with documented authoritative references rather than hardcoded constants.
5. **Explicit Execution Delay & Freeze Splitting:** Orders generated from observation timestamp $t_{\text{signal}}$ cannot fill at $t_{\text{signal}}$ quotes retroactively; earliest fill check occurs at $t_{\text{exec}} \ge t_{\text{signal}} + \Delta_{\text{latency}}$ on quotes with `available_at_utc <= t_exec`.

---

## 2. Quote Eligibility, Conservative Fallbacks & Slippage Model

### 2.1 Execution Quote Resolution Matrix

When an order arrives at `exec_utc` for `direction_action` (`BUY` vs `SELL`) on contract $i$:

| Available Data at `exec_utc` | Primary Fill Anchor | Liquidity / Depth Handling | Provenance Flag Emitted |
| :--- | :--- | :--- | :--- |
| **`GOLD` quote (`bid`, `ask`, `bid_size`, `ask_size` present, $0 < \text{bid} \le \text{ask}$)** | `BUY`: `ask`; `SELL`: `bid` | Fill up to `avail_depth` (`ask_size` / `bid_size`) at L1; overflow either partially fills OR incurs configured depth-walk impact `delta_impact` | `EXECUTION_L1_QUOTE` |
| **`SILVER` quote (`bid`, `ask` present; `bid_size` / `ask_size` is `None`)** | `BUY`: `ask`; `SELL`: `bid` | Depth bounded via configured `max_volume_participation * bar_volume` (if volume available) or strict conservative max lots `fallback_max_contracts_per_bar`; adds configured `missing_depth_slippage` | `EXECUTION_NO_DEPTH_CAP` |
| **`SILVER` EOD / `closing_settlement_price` or `vwap` only (missing `bid`/`ask`)** | Reference `ref_px` adjusted adversely by half modeled spread: `BUY`: `ref_px + 0.5 * S_model`, `SELL`: `ref_px - 0.5 * S_model` | **Strict Mode:** Reject order (`REJECTED_MISSING_TWO_SIDED_QUOTE`). **Research Mode:** Requires explicit `SpreadFallbackPolicy` (`max(min_ticks * tick_size, rel_half_spread * ref_px)`) + max participation cap | `FALLBACK_SYNTHETIC_SPREAD_USED` |
| **One-sided quote only (e.g., `ask` present, `bid = None` on `SELL` — deep OTM Indian options)** | `SELL` with `bid = None` (no buyer!) cannot fill safely at mid/LTP | Must **REJECT** sell order or require explicit floor (`None -> no_fill`) unless user opts into deep-haircut policy (`max(tick_size, haircut * ask)`) flagged prominently | `ONE_SIDED_BOOK_REJECTION` or `ONE_SIDED_HAIRCUT_FILL` |
| **`BRONZE` / `REJECTED` / Halted (`TradingSessionStatus != REGULAR`) / Freeze Breach without split** | Unfillable | Order rejected (`OrderRejectionReason`), never fabricated | `ORDER_REJECTED` |

### 2.2 Market Impact & Slippage Decomposition
Total modeled per-unit adverse slippage beyond L1 top-of-book $\Delta_{\text{slip}, i} \ge 0$ decomposes transparently into:
$$\Delta_{\text{slip}, i} = \Delta_{\text{latency}, i} + \Delta_{\text{depth\_impact}, i}$$
- **Effective Fill Price:**
  - `BUY`: $P_{\text{fill}, i} = \lceil (\text{Anchor}_{\text{ask}, i} + \Delta_{\text{slip}, i}) / \text{tick\_size} \rceil \cdot \text{tick\_size}$
  - `SELL`: $P_{\text{fill}, i} = \max\big(\text{tick\_size},\; \lfloor (\text{Anchor}_{\text{bid}, i} - \Delta_{\text{slip}, i}) / \text{tick\_size} \rfloor \cdot \text{tick\_size}\big)$
- **Linear / Concave Volume-Participation Depth Walk:**
  $$\Delta_{\text{depth\_impact}, i} = s_{\text{base}} \cdot \mathbf{1}_{q > q_{\text{L1}}} + k_{\text{impact}} \cdot \sigma_i \cdot P_{\text{mid}, i} \cdot \left(\frac{q_{\text{exec}}}{V_{\text{bar}, i}}\right)^{\eta}$$
  with configurable parameters ($\eta \in \{0.5, 1.0\}$ default `0.5` square-root impact; capped/rejected when $q_{\text{exec}} / V_{\text{bar}, i} > \text{max\_participation\_ratio}$, e.g. `0.10`). If `V_bar` is absent/`0` and `q > L1_depth`, strict mode caps fill at `L1_depth` rather than manufacturing unlimited liquidity.
- **Timing & Latency Slippage:** Measured directly when evaluating the actual quote snapshot at $t_{\text{exec}} = t_{\text{signal}} + \Delta_{\text{latency}}$ (for tick/1m feeds) or configured volatility-scaled drift jitter for coarse bars.

---

## 3. Order Timing, Freeze Limits & Rejection Conditions

Every order routed through the `ExecutionSimulator` passes deterministic pre-trade checks in order:
1. **Calendar & Session Gate:** Verify `exec_utc` lies within regular trading session (`TradingSessionStatus.REGULAR`) excluding unplanned halts/circuits, and `exec_date <= contract.expiration_date`.
2. **Lifecycle & Quality Gate:** Verify contract status is `ACTIVE` at `exec_utc` and quote meets minimum grade (`>= policy.min_execution_grade`).
3. **Quantity & Lot Integrity:** Quantity must be a strict positive `Decimal` compliant with lot increment (integer contracts $\ge 1$); invalid quantities reject (`INVALID_LOT_QUANTITY`).
4. **NSE Freeze Quantity Handling:** For order quantity $Q > Q_{\text{freeze}}$ (`CanonicalInstrumentRecord.freeze_quantity`, e.g., NSE index freeze thresholds), configurable policy either:
   - **`REJECT_ABOVE_FREEZE`:** Rejects oversized single order immediately.
   - **`SLICE_INTO_CHILD_ORDERS`:** Splits deterministically into $m = \lceil Q / Q_{\text{freeze}} \rceil$ sequential child orders, incurring multi-slice depth consumption and latency slippage across consecutive time/queue ticks!
5. **Margin & Cash Buying-Power Gate (`MarginReservationMode`):** Verify account has sufficient free margin / cash for initial premium debit + estimated transaction charges + short-option initial margin before permitting fill (`INSUFFICIENT_MARGIN_OR_CASH`). Multi-leg defined-risk spreads use `STRATEGY_NET_MARGIN_LOCK` for atomic package checks and default `LONG_HEDGE_FIRST` leg ordering inside `SEQUENTIAL_LEG_ORDER` so protective wing margin offsets apply before validating short-leg margin.

---

## 4. Multi-Leg Execution Semantics & Legging Risk Analysis

Evaluating multi-leg strategies (vertical spreads, straddles, strangles, iron condors, calendar/diagonal spreads) requires explicitly modeling how $N$ correlated orders clear the book. Replacing 4-leg fills with simultaneous frictionless mid-prices masks the #1 real-world drag in retail/institutional NSE options trading: **legging slippage & asymmetric partial fills**.

| Multi-Leg Mode | Mechanics in Simulator | Partial / Rejection Behavior | P&L & Risk Impact vs Idealized Baseline |
| :--- | :--- | :--- | :--- |
| **`SIMULTANEOUS_PACKAGE` (Idealized / Spread-Order Reference)** | Submits all $N$ legs at $t_{\text{exec}}$ under identical snapshot; fills simultaneously at respective `BUY=ask` / `SELL=bid` | **All-or-None (`AON_PACKAGE`)** if *any* leg lacks `AON` minimum depth ratio, OR **Pro-Rata Scaled (`COMMON_RATIO_FILL`)**: caps ALL legs at $q_{\text{fill}} = \min_k \lfloor \text{avail}_k / \text{ratio}_k \rfloor$ so hedged leg ratios remain exact! | Preserves spread neutrality; still pays full bid-ask cross on every leg unless explicit exchange spread-order book data exists (rare for 3–4 leg NSE books). |
| **`SEQUENTIAL_LEG_ORDER` (Realistic NSE Multi-Leg Basket)** | Routes legs sequentially in configured priority (`ILLIQUID_FIRST`, `LONG_HEDGE_FIRST`, `SHORT_FIRST`, or `LEG_INDEX_ORDER`), advancing clock by $\Delta t_{\text{leg\_gap}}$ (e.g., `50ms–1000ms` or next snapshot) between legs | If Leg $k$ fills and Leg $k+1$ rejects or partially fills, book holds **temporarily unhedged naked legs** across intermediate spot moves until rescue/cancel-replace (`UNHEDGED_LEGGING_EXPOSURE` event)! | **Severe adverse tail risk:** During fast underlying moves (e.g., expiry-day spikes), filling short leg first then failing/slipping on protective wing turns a defined-risk spread into temporary unlimited loss until emergency unwind crosses spread back. |
| **`INDEPENDENT_LEG_FILLS`** | Submits all $N$ child orders concurrently at $t_{\text{exec}}$; each leg fills independently up to its own quote & depth | Produces imbalanced leg ratios (`ratio_mismatch = True`); invokes configurable **`ImbalanceResolutionPolicy`**: (`KEEP_AS_STANDALONE`, `SCALE_BACK_UNHEDGED_ON_NEXT_BAR`, `FORCE_FLATTEN_WITH_EXTRA_CROSS`) | Quantifies exact **legging cost** = Realized Strategy P&L (Sequential/Independent) − Simultaneous Reference P&L. |

---

## 5. Versioned Indian Transaction-Cost & Statutory Charge Architecture

Indian derivatives transaction charges depend on **trade side (`BUY` vs `SELL`), option settlement vs square-off (`SQUARE_OFF` vs `EXERCISED_ITM`), notional strike-plus-premium vs premium-only base, and effective enactment dates**. Therefore, no current statutory tax numbers are hardcoded into calculation engines.

### 5.1 Charge Component Model (`VersionedFeeSchedule`)

Every schedule carries immutable metadata:
- `schedule_id: str`, `jurisdiction: "IN"`, `exchange: "NSE" | "BSE"`, `segment: "NFO" | "BFO"`
- `effective_from_date: date`, `effective_to_date: date | None`
- `authoritative_source_references: tuple[str, ...]` (mandatory citations requiring periodic verification against primary circulars before live parameter updates):
  1. **Securities Transaction Tax (STT):** Union Finance Act amendments (Ministry of Finance / Income Tax Dept, *Chapter VII Finance (No. 2) Act, 2004* & NSE Clearing circulars — explicitly parameterizing separate rate fields for `stt_option_sell_rate_on_premium` vs `stt_option_exercise_rate_on_settlement_notional` with configurable rounding `ROUND_HALF_UP_INR` per contract note rules!).
  2. **Exchange Transaction Charges:** Official NSE Circulars (*Consolidated Circular — Futures & Options Segment*) — tier-agnostic flat worst-case or slabbed premium-based rate (`exchange_txn_rate_on_premium`).
  3. **SEBI Turnover Charges:** SEBI (*Payment of Fees and Mode of Payment Regulations*) — configurable rate per unit notional/turnover (`sebi_turnover_rate`).
  4. **IPFT / Clearing Fee:** NSE Investor Protection Fund Trust levy (`ipft_rate_on_premium`), if applicable in target segment.
  5. **Stamp Duty:** Indian Stamp Act, 1899 (amended 2019 / Rules effective July 2020) — **buy-side only** (`stamp_duty_option_buy_rate_on_premium`), never applied on sell side.
  6. **GST:** GST Council notifications — configurable percentage (`gst_rate`, e.g., parameterized applied strictly on taxable service base: `brokerage + exchange_txn_charge + sebi_turnover_charge + ipft_fee`, never on STT or Stamp Duty!).
  7. **Brokerage Model (`BrokerageModel`):** `FLAT_PER_ORDER`, `FLAT_PER_CONTRACT`, `PERCENT_OF_PREMIUM_CAPPED`, or tiered discount-vs-full-service broker profiles.

### 5.2 Deterministic Fee Calculation Contract (`TransactionCostBreakdown`)

For each fill (or expiry exercise settlement) with `direction_action`, `premium_turnover = fill_price * multiplier * fill_quantity`, and `settlement_notional` (at exercise):
```text
brokerage             = brokerage_model.compute(...)
exchange_txn_fee      = round_charge(premium_turnover * schedule.exchange_txn_rate)
sebi_turnover_fee     = round_charge(premium_turnover * schedule.sebi_turnover_rate)
ipft_fee              = round_charge(premium_turnover * schedule.ipft_rate)
gst                   = round_charge((brokerage + exchange_txn_fee + sebi_turnover_fee + ipft_fee) * schedule.gst_rate)
stt                   = round_charge(...)   # Buy: 0; Sell: on premium_turnover; ITM Exercise: on configured statutory exercise base
stamp_duty            = round_charge(...)   # Buy: on premium_turnover; Sell: 0
total_charge          = brokerage + exchange_txn_fee + sebi_turnover_fee + ipft_fee + gst + stt + stamp_duty >= 0
```
Every component is stored individually on `FillRecord` and summed into the immutable Trade & Cash Ledgers (`TradeLedgerEntry`), allowing full attribution of gross alpha versus execution slippage vs brokerage vs statutory taxes.

---

## 6. Sensitivity & Cost-Stress Contract

Every backtest report supporting Phase 10 must record execution friction sensitivity by preserving deterministic replay metadata enabling re-evaluation at `1.0x`, `1.5x`, `2.0x`, and `3.0x` modeled slippage/spread friction. Strategies whose positive expectancy disappears at `1.5x` modeled spread/slippage are flagged explicitly (`FRAGILE_TO_EXECUTION_COSTS`) in performance validation summaries.

---

## 7. Phase 10.5 Implemented Execution & Fee Engine (`backtesting/execution/`)

Phase 10.5 implements the deterministic pure-`Decimal` historical execution and versioned fee engine outside `core/`:

1. **Order State Machine & Cancel/Fill Race Semantics (`lifecycle.py`, `models.py`):**
   - `ExecutionOrderTracker` enforces valid lifecycle transitions (`CREATED -> SUBMITTED -> ACCEPTED -> PARTIALLY_FILLED -> FILLED`, plus `CANCEL_PENDING`, `CANCELLED`, `EXPIRED`, `REJECTED`), latency timelines (`decision <= submitted <= accepted <= eligible_execution`), duplicate `fill_id` prevention, anti-overfill bounds, monotonic timestamps, and post-terminal immutability.
   - Simultaneous cancel-vs-fill ties (`effective_cancel_utc == check_utc`) resolve deterministically via `CancelFillRacePolicy.CANCEL_WINS` (default conservative cancellation) or `CancelFillRacePolicy.FILL_IF_ELIGIBLE` (executes eligible fill, then cancels residual quantity). Supports `DAY`, `IOC`, `FOK`, and `GTC`.
2. **Causal Pricing, Liquidity Classification & Non-Fabrication (`liquidity.py`, `pricing.py`, `simulator.py`):**
   - `HistoricalExecutionSimulator` retrieves contracts, quotes, and OHLCV bars exclusively via `CausalDataView`, enforcing `available_at_utc <= check_utc <= clock_utc`, regular session calendar gates (`HistoricalExchangeCalendar`), `tick_size` alignment, and dynamic `freeze_quantity` slicing/rejection.
   - Liquidity capacity separates `OBSERVED_L1_SIZE`, `ESTIMATED_VOLUME_PARTICIPATION`, `ASSUMED_FALLBACK_CAP`, and `UNAVAILABLE`; EOD Bhavcopy (`DataOrigin.EXCHANGE_SETTLEMENT`) is never misclassified as L1 depth and rejects under `STRICT_OBSERVED_ONLY`. One-sided books reject by default (`ONE_SIDED_BOOK_UNFILLABLE`), and ambiguous OHLCV intraday limit bars reject by default under `OHLCVAmbiguousLimitPolicy.CONSERVATIVE_REJECT`.
   - `round_price_to_tick_against_trader()` rounds `BUY` fills ceiling-up and `SELL` fills floor-down (`>= tick_size`), rejecting `LIMIT` orders if post-slippage/rounded prices breach `limit_price`. Emits Phase 10.4 `SimulationEvent` records (`ORDER_FILL`, `ORDER_PARTIAL_FILL`, `ORDER_REJECT`).
3. **Multi-Leg Execution & Versioned Fees (`multileg.py`, `fees.py`):**
   - `execute_multileg_package()` supports `SIMULTANEOUS_PACKAGE` (`ALL_OR_NONE` and exact GCD `COMMON_RATIO_PRO_RATA` scaling), `SEQUENTIAL_LEG` (`LONG_HEDGE_FIRST` default, `SHORT_FIRST`, `ILLIQUID_FIRST`, `LEG_INDEX_ORDER` with `LEGGING_GAP_UNHEDGED` reporting), and `INDEPENDENT_LEG` (`PARTIAL_PACKAGE_UNHEDGED` diagnostics).
   - `VersionedFeeScheduleRegistry` & `calculate_transaction_costs()` require caller-supplied effective-dated statutory rates (zero hardcoded tax rates), apply GST strictly to taxable service components, enforce buy-only stamp duty and side/exercise-basis STT, deduplicate flat per-order brokerage across partial fills, and mark omitted rate components as `UNCONFIGURED_UNAVAILABLE`.

---

## 8. Phase 10.6 Execution-to-Accounting & Settlement Integration

Phase 10.5 `ExecutionReport` outputs flow directly into Phase 10.6 `FourLedgerAccountant.ingest_execution_report()` and `process_contract_expiry_settlement()`:

1. **Fee Allocation & Cash Flow Separation:** Premium notionals post separately from statutory fee charges (`OPTION_PREMIUM_PAID`/`RECEIVED` vs `TRANSACTION_FEE_AND_TAX` / `FORCED_LIQUIDATION_FEE_OR_ADJUSTMENT`) so per-fill transaction costs pro-rate without rounding drift across partial closes and reversals (`SUM(allocated) == original_fee`).
2. **Exercise STT & Physical Settlement Integration:** ITM cash exercise applies `VersionedFeeSchedule` under `FeeChargeBasis.OPTION_EXERCISE_SETTLEMENT` against settlement notional (`settlement_spot * multiplier * qty`), while `AUTO_SQUARE_OFF_PRE_EXPIRY` invokes `HistoricalExecutionSimulator` cleanly prior to expiry. Partial square-off fills leave remaining open contracts explicitly unsettled (`UNSETTLED_MISSING_PRICE`) until closed or T+1 liquidated.

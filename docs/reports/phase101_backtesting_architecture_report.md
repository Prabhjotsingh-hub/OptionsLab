# OptionsLab — Phase 10.1 Architecture & Research Design Report
# Historical Backtesting & Empirical Model Validation

**Mode:** Architecture & Research Design Only (No Production Code Implemented)  
**Verified Baseline Commit:** `581efd94442d5ae66573fd99e547e1cae129d15c` (`feat(portfolio): complete Phase 9 integration and final audit`)  
**Branch / Remote Sync:** `master == origin/main == 581efd94442d5ae66573fd99e547e1cae129d15c`, clean working tree  
**Python / Runtime Stack:** Python `3.12.10`, Pydantic v2 (`>=2.10.0`), strict pure-`Decimal` `core/` (`ADR-003`), `market_data/` REST/WS infrastructure (`httpx`, `websockets`, `protobuf`), zero external `numpy`/`scipy`/`pandas`/`sqlalchemy` installed in `pyproject.toml`.

---

## 1. Executive Summary

Phase 10.1 establishes a rigorous, institutional-grade engineering and quantitative research specification for **Historical Options Backtesting & Empirical Model Validation** in OptionsLab. Rather than building an optimistic vectorized payoff simulator that confuses theoretical BSM or closing LTP values with tradable market reality, the architecture enforces five core disciplines:

1. **Zero Silent Quote Fabrication & Non-Leakage:** Observed two-sided L1 quotes (`GOLD`), EOD closing settlements (`SILVER`), partial LTP-only records (`BRONZE`), and synthetic/theoretical marks (`SYNTHETIC_THEORETICAL`) remain strictly segregated. Lookahead bias is blocked mechanically by point-in-time `available_at_utc <= clock_utc` causal guards and append-only historical instrument versioning (`HistoricalInstrumentVersion`) capturing expired, delisted, and corporate-action-adjusted contracts.
2. **Realistic NSE Derivatives Execution Simulator:** Prohibits frictionless fills at mid, LTP, candle close, or BSM theoretical prices. Models L1 bid/ask crossing, depth capacity, volume-participation impact, freeze-quantity splitting, explicit execution delay, conservative quote-fallback penalties, versioned effective-dated Indian statutory levies (brokerage, STT vs Exercise STT, Exchange txn fees, SEBI fees, Stamp Duty, GST), and multi-leg **legging risk** (`SIMULTANEOUS_PACKAGE`, `SEQUENTIAL_LEG_ORDER`, `INDEPENDENT_LEG_FILLS`, and partial fills).
3. **Immutable Append-Only Portfolio Accounting:** Enforces exact Cash, Position, Trade (FIFO/specific lot), and Order/Fill ledgers without mutating existing Phase 1–9 `core/` models or double-counting `OptionPosition.net_initial_cash_flow` inside cash balances. Explicitly distinguishes NSE cash-settled index expiries from physically settled stock F&O expiries (`AUTO_SQUARE_OFF_PRE_EXPIRY` vs `PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT`) and prevents negative/zero-credit return denominator errors and account-ruin division by zero.
4. **Statistical Research Integrity & VaR/ES Empirical Backtesting:** Prohibits random train/test splitting and invalid annualization on short/sparse option tracks. Mandates purged & embargoed walk-forward windows, single-use cryptographically locked final holdouts, regime slicing, Deflated Sharpe Ratio / FDR multiple-testing controls, and clean hypothetical-portfolio VaR/ES backtesting (`Kupiec POF`, `Christoffersen Independence & Conditional Coverage`, `Basel Traffic Light`, `McNeil–Frey`, and `Acerbi–Szekely Z1/Z2`).
5. **Protected Pure-`Decimal` Boundary (`ADR-003`):** Existing Phase 1–9 `core/` modules remain completely unmodified and free of historical data I/O or statistical dependencies.

---

## 2. Actual Baseline & Existing Architecture Verification

Inspection of commit `581efd94442d5ae66573fd99e547e1cae129d15c` verified every detail below directly from source files (zero unverified claims):

| Subsystem | Inspected Modules | Verified Capabilities & Relevant Gaps for Phase 10 |
| :--- | :--- | :--- |
| **Core Payoff & Strategy** | `core/payoff.py`, `core/strategy_payoff.py`, `core/models/option.py`, `core/models/position.py`, `core/models/strategy.py` | Frozen pure-`Decimal` models (`OptionContract`, `OptionPosition`, `Strategy`, `StrategyLeg`); explicit `multiplier`, `exercise_style`, `settlement_type`; signed premium flows cleanly separated from `transaction_cost`. *Gap:* Single-underlying `Strategy`, no multi-period trading ledger or corporate-action conversion chain. |
| **Pricing, Greeks & Volatility** | `core/pricing.py`, `core/greeks.py`, `core/volatility.py`, `core/models/market.py` | Pure-`Decimal` BSM (`prec` adaptive up to `2200`), analytical Greeks, HV/IV inversion, smile/skew/surface. `MarketQuote` explicitly keeps missing `bid`/`ask`/`last_price` as `None`. |
| **Portfolio & Risk Engines** | `core/models/portfolio.py`, `core/models/portfolio_valuation.py`, `core/models/portfolio_risk.py`, `core/models/portfolio_stress.py`, `core/covariance.py`, `core/portfolio_risk.py` | Disjoint `Portfolio` wrapping `PortfolioPosition`/`PortfolioStrategy`/`PortfolioCashBalance`, local-before-FX valuation & cross-terms, Complete-Pivoted Cholesky & Jacobi, Historical / Delta-Normal / Multi-Factor MC VaR & ES, Euler & incremental attribution, stress testing & reverse search. *Gap:* Snapshot risk calculators only; zero historical trading replay or Kupiec/Christoffersen/ES calibration checks. |
| **Market Data & Providers** | `market_data/protocols.py`, `market_data/instruments.py`, `market_data/alignment.py`, `market_data/providers/upstox.py`, `market_data/providers/angelone.py`, `market_data/service.py` | Upstox exposes historical underlying/BOD candles (`1m`–`1mo`) & **live active** option chains; Angel One exposes candles (`1m`–`1d`) and **raises `ProviderUnavailableError` on `get_option_chain()`**. Both parse live daily BOD masters dropping expired contracts. Neither includes expired multi-year option-chain quote archives. |
| **Config & Environment** | `pyproject.toml`, `config/settings.py`, `core/exceptions.py`, `core/enums.py`, `core/validators.py` | Only `pydantic`, `pydantic-settings`, `httpx`, `protobuf`, `websockets`, `streamlit` installed; **no `numpy`/`scipy`/`pandas`/`pyarrow`/`sqlalchemy` installed**. |

---

## 3. Companion Design Specifications (Deliverables Index)

All Phase 10.1 detailed specifications live across four dedicated sibling documents paired with this report:

1. [`docs/HISTORICAL_DATA_REQUIREMENTS.md`](../HISTORICAL_DATA_REQUIREMENTS.md) — Historical NSE data taxonomy, `HistoricalInstrumentVersion`, `HistoricalOptionChainSnapshot`, rate/dividend carry, NSE corporate actions, IST exchange calendar/sessions/holiday-shifted expiries, provenance hashes, `GOLD`/`SILVER`/`BRONZE`/`REJECTED` grading, zero bid/ask fabrication rules, and `HistoricalMarketDataSource` provider protocol.
2. [`docs/BACKTESTING_ARCHITECTURE.md`](../BACKTESTING_ARCHITECTURE.md) — Modular `backtesting/` + `market_data/historical/` subsystem design, Hybrid Event-Driven architecture, exact 11-tier causal priority queue `(timestamp, priority_rank, sequence_id)`, `CausalDataView` anti-lookahead proxy, 4-ledger accounting model, equity conservation identities, NSE cash vs physical settlement handling, resource caps, storage abstraction, and future paper-trading parity.
3. [`docs/EXECUTION_MODEL.md`](../EXECUTION_MODEL.md) — Quote resolution rules, depth exhaustion & square-root participation impact, latency slippage, NSE freeze limits, one-sided book rejections, 4 multi-leg execution modes (`SIMULTANEOUS_PACKAGE`, `SEQUENTIAL_LEG_ORDER`, `INDEPENDENT_LEG_FILLS`, partial fills + legging rescue), and parameterized `VersionedFeeSchedule` for Indian statutory charges (STT, Exercise STT, Exchange txn, SEBI, Stamp Duty, GST, Brokerage).
4. [`docs/MODEL_VALIDATION_METHODOLOGY.md`](../MODEL_VALIDATION_METHODOLOGY.md) — Performance metric formulas & suppression rules, overlapping trades & idle-cash carry consistency, why random splitting fails, Purged & Embargoed Walk-Forward protocol, one-shot holdout lock, regime slicing, Deflated Sharpe / FDR / block bootstrap, empirical VaR/ES clean hypothetical P&L backtesting (`Kupiec`, `Christoffersen`, `Basel`, `McNeil–Frey`, `Acerbi–Szekely`), and independent oracle plan.

---

## 4. Architecture Diagrams

### 4.1 High-Level Causal Backtest Data & Event Flow

```mermaid
sequenceDiagram
    participant HStore as HistoricalMarketDataSource (market_data/historical/)
    participant Queue as Causal EventQueue (backtesting/clock.py)
    participant Strat as StrategyLogic (CausalDataView only)
    participant Exec as ExecutionSimulator (execution.py + fees.py)
    participant Acct as 4-Ledger Accounting (accounting.py)
    participant Core as Phases 1-9 core/ (UNMODIFIED)

    HStore->>Queue: Emit Pre-Open Calendar, Corp Actions, Bars, Option Snapshots (available_at_utc <= t)
    Queue->>Acct: Rank 20: CORPORATE_ACTION (version contract, non-realized conversion)
    Queue->>Acct: Rank 60: ORDER_FILL (process pending orders whose exec_utc <= t)
    Queue->>Strat: Rank 70: STRATEGY_SIGNAL via read-only CausalDataView(t)
    Strat-->>Queue: Submit OrderIntent (eligible exec_utc = t + latency)
    Queue->>Exec: Route eligible OrderIntent against GOLD/SILVER quote & depth at exec_utc
    Exec-->>Acct: Emit FillRecord + VersionedFeeSchedule breakdown
    Acct->>Core: Rank 90/95: Expiry Payoff / BSM Marks / Portfolio Valuation Snapshot
    Queue->>Core: Rank 100: VaR/ES Forecast Snapshot -> Validation Registry
```

---

## 5. Summary of Key Data Schemas & Event Lifecycle

- **Historical Market Schemas (`market_data/historical/models.py`):**
  - `HistoricalInstrumentVersion`: `canonical_contract_id`, `exchange`, `segment`, `exchange_token`, `strike_price`, `expiration_date`, `multiplier`, `tick_size`, `freeze_quantity`, `settlement_type`, `exercise_style`, `effective_from_utc`, `effective_to_utc`, `lifecycle_status`, `is_weekly`, `parent_revision_id`.
  - `HistoricalOptionChainSnapshot` & `HistoricalOptionQuoteRecord`: `observation_timestamp_utc`, `available_at_utc`, `snapshot_hash`, `data_grade` (`GOLD`, `SILVER`, `BRONZE`, `REJECTED`), `data_origin`, `bid`, `ask`, `bid_size`, `ask_size`, `last_price`, `closing_settlement_price`, `volume`, `open_interest`, `change_in_open_interest`, isolated `provider_*` analytics.
- **Event Queue Priority Order:** Strictly monotonic tuple `(event_timestamp_utc, priority_rank, sequence_id)`:
  `10 CALENDAR_PRE_OPEN` → `20 CORPORATE_ACTION` → `30 MARKET_OPEN` → `40 MARKET_DATA_TICK/SNAPSHOT` → `50 MARGIN_OR_RISK_CHECK` → `60 ORDER_FILL` → `70 STRATEGY_SIGNAL` → `80 MARKET_CLOSE` → `90 EXPIRY_SETTLEMENT` → `95 VALUATION_MARK` → `100 RISK_FORECAST_AUDIT`.
- **Ledger Invariants:** Every bar & run verifies `TotalEquity_t == CashBalance_t + Sum(Open_MTM_t)` and `Equity_change == Realized_Gross_PnL + Unrealized_Gross_PnL - Cumulative_Fees_Taxes` strictly inside pure-`Decimal` arithmetic.

---

## 6. Fifteen Architecture Decisions (Alternatives, Trade-Offs & Risks)

| # | Decision Topic | Selected Choice | Rejected Alternatives & Rationale | Key Risk & Mitigation |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Simulation Architecture** | **Hybrid Event-Driven Execution + Scheduled Bar/Snapshot Valuation** | *Pure vectorized bar arrays* fail multi-leg sequential fills & intraday triggers; *L3 full tick replay* is data-unavailable & slow in pure `Decimal`. | Moderate orchestration complexity -> bounded by strict deterministic `(ts, rank, seq)` priority tuple. |
| **2** | **Historical Data Normalization** | Strict non-fabricating `GOLD`/`SILVER`/`BRONZE`/`REJECTED` grading + `DataOrigin` tagging | *Gap-filling missing bid/ask with LTP/close/BSM* hides illiquidity & inflates short-gamma Sharpe. | Sparse historical L1 options coverage -> explicit fallback flag + punitive synthetic spread mode for EOD `SILVER` data. |
| **3** | **Instrument Identity & Lifecycle** | Append-only `HistoricalInstrumentVersion` keyed by `[effective_from, effective_to)` | *Mutating live `InstrumentRegistry` records* or overwriting corporate-action strikes breaks audit replay & loses delisted names. | Storage growth over 10+ years -> partition snapshot store by underlying & expiry month. |
| **4** | **Execution Simulation** | Spread-crossing (`BUY=ask`/`SELL=bid`) + square-root depth/volume impact + latency delay + tick rounding + freeze caps | *Mid/LTP/Close/BSM fills* wildly overstate options returns. | Parameter sensitivity of impact `k_impact` -> mandatory `[1x, 1.5x, 2x, 3x]` friction sensitivity sweep. |
| **5** | **Multi-Leg Fill Handling** | Explicit mode selector: `SIMULTANEOUS_PACKAGE` (AON / ratio-scaled), `SEQUENTIAL_LEG_ORDER` (`LONG_HEDGE_FIRST` default), `INDEPENDENT_LEG_FILLS` + legging rescue | *Single atomic mid-price basket assumption* masks naked intermediate delta spikes & partial leg asymmetry. | Sequential margin spike during partial leg fill -> atomic `STRATEGY_NET_MARGIN_LOCK` & `LONG_HEDGE_FIRST` ordering. |
| **6** | **Portfolio Accounting** | Four immutable append-only pure-`Decimal` ledgers (`Order/Fill`, `Trade/FIFO Lot`, `Position`, `Cash/Margin`) + T+1 delivery settlement option | *Single mutable balance or mixing `OptionPosition.net_initial_cash_flow` with `CashBalance`* double-counts premiums or fakes short-sale profit. | Credit spread zero-denominator return error -> divide returns by Committed Capital / Initial Equity + `BANKRUPT_STOP_OUT` guard. |
| **7** | **Backtest Result Schema** | Immutable Pydantic v2 `BacktestRunResult` separating MTM curve, realized/unrealized gross P&L, fee breakdown, equity reconciliation, & warning flags | *Flat summary scalar dict* conceals incomplete runs, degraded quotes, and suppressed annualization. | Schema bloat on huge runs -> stream per-bar diagnostics or summarize fill logs beyond cap safely. |
| **8** | **Run Reproducibility** | `BacktestRunManifest` binding raw SHA-256 dataset hash, sorted-JSON config/fee/margin hashes, seed, Git commit, Python/pkg versions | *Unversioned script runs* prevent diagnosing drift across fee schedules or data vendor revisions. | Mutated external CSVs -> verify input checksums prior to executing engine. |
| **9** | **Statistical Validation** | Purged & Embargoed Walk-Forward (rolling/expanding), single-use hash-locked holdout, Deflated Sharpe / FDR, & block bootstrap CIs | *Random k-fold CV* leaks option path autocorrelation & volatility clustering; repeated holdout tuning causes false discoveries. | Small trade counts (`< 30` OOS cycles) -> enforce minimum sample gates before pass/fail verdict. |
| **10** | **Risk-Model Backtesting** | Clean Frozen-Portfolio Hypothetical P&L vs Phase 8/9 VaR/ES via `Kupiec POF`, `Christoffersen LR_ind/LR_cc`, `Basel TL`, `McNeil–Frey`, `Acerbi–Szekely Z1/Z2` | *Dirty actual P&L comparison* conflates intraday turnover with model miscalibration; *passing unit tests* != statistical calibration. | Low power at `99%` VaR over `250` days -> combine Basel Traffic Light, `95%` ES testing, & exception clustering diagnostics. |
| **11** | **Storage Strategy** | Protocol `HistoricalSnapshotStore`: compressed JSONL + stdlib `sqlite3` (zero new dependencies) with future Parquet (`pyarrow`) slot | *Immediate DuckDB/Parquet/SQLAlchemy mandates* require installing heavy binary dependencies disallowed in Phase 10.1. | Large intraday chains slower in JSONL/SQLite -> partition by date & swap `HistoricalSnapshotStore` to Parquet later seamlessly. |
| **12** | **Provider Abstraction** | Causal `HistoricalMarketDataSource` supporting Bhavcopy archives, self-captured live Upstox/AngelOne stores, & `MockHistoricalDataProvider` | *Hardcoding one paid vendor API* blocks reproducible offline testing without subscriptions. | Heterogeneous vendor timestamps -> strict UTC + `available_at_utc` enforcement in adapter layer. |
| **13** | **Performance & Resource Limits** | Explicit caps (`7,500` days, `5M` events, `250K` orders, `1,000` concurrent positions, `2,500` chain entries/snapshot) + streaming window iteration | *Loading multi-year 1m option chains into RAM* causes OOM & hangs in pure `Decimal`. | Pre-flight budget Estimator rejecting oversized multi-leg grids cleanly with `BacktestResourceLimitError`. |
| **14** | **Integration with Phases 1–9** | Consume `core/` strictly read-only from outside `core/` (`backtesting/` & `market_data/historical/`) via `to_core_portfolio(as_of)` snapshot adapters | *Placing simulation/SQLite/stats inside `core/`* breaks `ADR-003` purity & bloats tested core modules. | Duplicating payoff or BSM code outside `core/` -> banned strictly; architectural tests verify calls route through `core.payoff`/`pricing`/`portfolio_risk`. |
| **15** | **Future Paper-Trading Readiness** | Unified `MarketEventStream`, `CausalDataView`, `OrderIntent`, `ExecutionGateway`, & `PortfolioLedger` consumer interfaces | *Designing batch-only scripts* would force complete strategy/accounting rewrite for live paper trading. | Accidental live broker wiring -> Stage 10 forbids live broker `OrderPlacement` adapters; paper adapter remains deferred to Phase 11+. |

---

## 7. Threats to Validity, Resource Constraints & Proposed Roadmap

### 7.1 Principal Threats to Validity & Controls
- **Survivorship Bias:** Preserving delisted NSE F&O stocks & expired contracts inside `HistoricalInstrumentVersion`.
- **Lookahead Leakage:** Dual timestamp enforcement (`observation_timestamp_utc` vs `available_at_utc <= clock_utc`), causal proxy `CausalDataView`, and `NEXT_SESSION_OPEN_CAUSAL` default lag for EOD Bhavcopy data.
- **Unrealistic Fill Prices & Legging Blindness:** Strict ban on silent LTP/mid fills, punitive fallback policies, volume participation caps, and explicit sequential legging risk modeling.
- **Data Snooping / Overfitting:** Researcher experiment counter `N_trials` feeding Deflated Sharpe Ratio, 2D parameter stability checks, and one-shot cryptographically locked final holdout.
- **Asymmetric Options Tail Illusion:** Mandatory skewness/kurtosis checks, `NON_GAUSSIAN_OPTIONS_SKEW` warning, empirical tail ES alongside Sharpe, and suppression of annualized return when tracks `< 90` days or `< 30` observations.

### 7.2 Proposed Phase 10 Implementation Sequence (10.2–10.10)

| Stage | Deliverable Modules (`market_data/historical/`, `backtesting/`) | Independent Acceptance Gate |
| :-: | :--- | :--- |
| **10.1** | Architecture, data, execution, accounting & validation design specs *(This Stage — Complete)* | Dual independent audits with 0 unresolved C/H/M findings; zero source code modified |
| **10.2** | `market_data/historical/models.py`, `calendars.py`: immutable `HistoricalInstrumentVersion`, `HistoricalOptionChainSnapshot`, `CorporateActionEvent`, `ExchangeCalendar`, `HistoricalDataGrade` | Strict validation, zero quote fabrication, IST/UTC & holiday expiry oracle tests |
| **10.3** | `market_data/historical/protocols.py`, `store.py`, `mock.py`, `nse_bhavcopy.py`: `HistoricalMarketDataSource`, SHA-256 `SQLite/JSONL` store, NSE Bhavcopy parser, offline mock fixtures | Causal `available_at_utc` leak-injection tests pass; zero dependency bloat; `MockHistoricalDataProvider` roundtrip |
| **10.4** | `backtesting/clock.py`, `events.py`, `strategy_api.py`: Priority queue `(ts, rank, seq)`, `CausalDataView`, freeze/calendar loop | Shuffle-invariance & lookahead-trap tests pass |
| **10.5** | `backtesting/execution.py`, `fees.py`: Quote-grade execution simulator, depth walk, multi-leg modes, `VersionedFeeSchedule` (statutory charge parameterization) | Spread/slippage, one-sided rejection, legging-cost divergence & Indian statutory charge penny-exact oracles pass |
| **10.6** | `backtesting/accounting.py`, `margin.py`: 4 append-only ledgers, FIFO/specific lot matching, NSE cash vs physical settlement, corporate action position transitions, `to_core_portfolio()` | Zero cash/Equity conservation residual (`<= 1e-24`), short equity neutrality, bonus/split invariant tests |
| **10.7** | `backtesting/performance.py`, `engine.py`: Strategy performance evaluation, cost-stress multipliers `[1x, 1.5x, 2x, 3x]`, benchmark comparison | Analytical MDD/Sharpe/Sortino/ruin-guard & annualization-suppression oracle tests pass |
| **10.8** | `backtesting/walk_forward.py`: Rolling/expanding walk-forward, purge/embargo, regime slicing, DSR, FDR, locked holdout registry | Synthetic leak-injection oracle confirms purged/embargoed fold isolation & holdout contamination block |
| **10.9** | `backtesting/risk_backtest.py`: Frozen hypothetical P&L builder + Kupiec POF, Christoffersen `LR_ind`/`LR_cc`, Basel TL, McNeil–Frey, Acerbi–Szekely `Z1`/`Z2` | Analytical Bernoulli & clustered crisis exception oracle verification ($\le 10^{-18}$) against Phase 8/9 VaR/ES |
| **10.10** | Full E2E Phase 10 integration (`MockHistoricalDataProvider` + Bhavcopy -> Strategy -> Walk-Forward -> Phase 9 VaR Backtest), docs updates, dual audits & closure | Full test suite + `ruff` + `mypy --strict` + pure-`core/` AST guard clean |

---

## 8. Mandatory Independent Audits & Remediation History

### Independent Audit #1
Audited all initial Phase 10.1 drafts across requirements completeness, financial realism, accounting integrity, leakage protection, statistical soundness, Phase 1–9 integration, and security/reproducibility:

| Finding ID | Severity | Affected Specification | Issue Identified | Remediation Applied |
| :--- | :--- | :--- | :--- | :--- |
| **A1-H01** | **High** | `MODEL_VALIDATION_METHODOLOGY.md` §1.1, `BACKTESTING_ARCHITECTURE.md` §4.3 | Division by `E_{t-1} <= 0` upon leveraged short-option ruin causes `ZeroDivisionError` or sign-inverted positive returns on crashes; subtracting `r_f` when `idle_cash_yield == 0` double-penalizes uninvested cash. | Added `BANKRUPT_STOP_OUT` account ruin guard halting ratio division cleanly on `E_t <= 0`, and enforced Cash-Carry Consistency Rule distinguishing risk-free swept Excess Sharpe from `ZERO_CASH_YIELD_ASSUMED` raw Sharpe. |
| **A1-H02** | **High** | `BACKTESTING_ARCHITECTURE.md` §3.1, `EXECUTION_MODEL.md` §3 | Sequential multi-leg execution could fail pre-trade short-leg margin check before protective wings fill, and margin checks at Priority `50` lacked explicit next-bar vs immediate liquidation action rules. | Added `MarginReservationMode.STRATEGY_NET_MARGIN_LOCK` (`LONG_HEDGE_FIRST` default sequential ordering) and explicit `MARGIN_BREACH_ACTION` (`LOG_DEFICIT_ONLY` vs `AUTO_LIQUIDATE_NEXT_BAR`). |
| **A1-M01** | **Medium** | `MODEL_VALIDATION_METHODOLOGY.md` §3.2 | Positive-loss convention Acerbi–Szekely $Z_2$ formula mistakenly added `+ 1` instead of subtracting from `1`, yielding $\mathbb{E}[Z_2] = +2$ instead of $0$, and lacked `ES <= 0` division guard. | Corrected exact formula to $Z_2 = 1 - \frac{1}{N(1-\alpha)}\sum \frac{L_t I_t}{\text{ES}_{\alpha,t}}$ (`< 0` = underestimation) and mandated residual fallback when $\text{ES}_{\alpha,t} \le 0$. |
| **A1-M02** | **Medium** | `BACKTESTING_ARCHITECTURE.md` §4.2 | Specifying persistent `EQUITY` stock holdings inside physical stock option settlement would require modifying `core.models.portfolio.Portfolio` (pure options + cash). | Replaced persistent stock holding assumption with deterministic `PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT` converting delivered shares back to `CashBalance` at $T+1$ opening auction with delivery costs, preserving `core/` 100% unmodified. |
| **A1-M03** | **Medium** | `BACKTESTING_ARCHITECTURE.md` §3.2 | Missing explicit causal execution lag rule when strategies consume EOD-only NSE Bhavcopy snapshots whose closing/settlement prices publish after `15:30 IST`. | Mandated explicit `CausalExecutionLagMode` (`NEXT_SESSION_OPEN_CAUSAL` default vs flagged `SAME_CLOSE_RESEARCH_APPROXIMATION`). |
| **A1-L01** | **Low** | `HISTORICAL_DATA_REQUIREMENTS.md` §2.2 | Omitted explicit point-in-time `is_weekly` series tag and strike-step ladder invariance caveat across multi-year NSE index updates. | Added `is_weekly` (`CanonicalInstrumentRecord.is_weekly` parity) and point-in-time strike ladder observation rule. |

### Independent Audit #2
Independently re-reviewed all five updated documents after Audit #1 remediation against `pyproject.toml`, `core/models/portfolio.py`, `core/models/market_data.py`, and Phase 9 audit invariants:
- Caught and resolved three second-pass improvements cleanly in-place prior to closure:
  1. **Missing $t+h$ Leg Marks in Clean VaR Hypothetical P&L (`MODEL_VALIDATION_METHODOLOGY.md` §3.1):** Explicitly banned substituting `0` for frozen portfolio legs missing valid `GOLD`/`SILVER` quotes at $t+h$; required explicit exclusion into `unbacktested_window_count` (or flagged `THEORETICAL_REVAL_FORECAST_AUDIT`).
  2. **Zero-Dependency Storage Alignment (`BACKTESTING_ARCHITECTURE.md` §5.4):** Verified `pyproject.toml` contains no Parquet/SQLAlchemy packages; added explicit `HistoricalSnapshotStore` protocol specifying compressed JSONL + stdlib `sqlite3` (outside `core/`) baseline with a clean future Parquet slot.
  3. **Walk-Forward Cycle Boundary Leakage (`MODEL_VALIDATION_METHODOLOGY.md` §2.2):** Added `NO_NEW_ENTRIES_NEAR_FOLD_END` rule paired with purging so training options do not force artificial mid-trade cutoff leakage near fold boundaries.
- **Audit #2 Final Verdict:** **Zero Critical, High, Medium, or unresolved Low findings.** All five deliverables are internally consistent, faithfully grounded in actual verified OptionsLab source contracts (`581efd9`), and ready to gate **Stage 10.2**.

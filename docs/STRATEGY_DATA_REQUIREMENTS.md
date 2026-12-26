# OptionsLab Phase 12 — Strategy Data, Provenance & Epistemic Safeguards Specification

**Document Status:** Phase 12.1 Data Governance Specification — **Synchronized with Phase 12.8 Implementation**

**Phase 12.1 Design Baseline:** `ae610503e611d99f093d3acedb3a47e208117b36`

**Scope:** Exact repository data inventory, required observed market feeds, epistemic provenance taxonomy, freshness/causality ceilings, and fail-closed rejection matrix across `strategy/`.

---

## 1. Honest Repository Data Reality Disclosure

Direct inspection of `C:\Users\Hp\OptionsLab\tests\fixtures\` confirms the repository currently contains **only one data-like fixture file**:
- `tests/fixtures/market_data/upstox_nse_bod_sample.json` (`3,603` bytes — sample NSE instrument-master BOD metadata only).

**Explicitly Absent Datasets (Must Be Ingested Externally Before Any Live or Empirical Claims):**
1. **Zero Historical NSE Equity / Index OHLCV Archives:** No multi-year NIFTY, BANKNIFTY, FINNIFTY, or F&O stock bars exist.
2. **Zero Historical L1 Option-Chain Quote Archives:** No timestamped historical option bid/ask/size/volume/OI snapshots exist.
3. **Zero Historical NSE F&O Bhavcopy Archives:** Although Legacy & UDiFF Bhavcopy parsers exist (`market_data.historical.bhavcopy`), zero historical CSV archives are stored.
4. **Zero Historical India VIX, Dividend/Corporate-Action Ledgers, or Risk-Free Yield Curves:** Zero macro volatility, dividend ex-date schedules, or OIS/T-bill rate curves exist outside unit test mocks.
5. **Zero External Broker Statutory Rate Tables Embedded:** `VersionedFeeScheduleRegistry` strictly forbids hardcoded Indian taxes (STT, GST, stamp duty, SEBI/exchange turnover charges); callers must supply dated `VersionedFeeSchedule` tables with authoritative citations.
6. **Provider Runtime Gap:** `AngelOneMarketDataProvider` raises `ProviderUnavailableError` for REST option chains; live option chains currently require `UpstoxMarketDataProvider` (`/v2/option/chain`) or an equivalent licensed L1 chain feed.

Consequently, Phase 12 MUST execute **cleanly and deterministically in synthetic research/test mode (`OperatingMode.SYNTHETIC_RESEARCH`) while flagging all outputs `SYNTHETIC_FIXTURE_ONLY`**, and MUST **fail closed (`LIVE_ANALYTICAL` / `HISTORICAL_BACKTEST`) whenever genuine observed datasets, L1 quotes, fee/margin schedules, or empirically validated ML artifacts are missing or stale**.

---

## 2. Epistemic Data-Origin Taxonomy (`EpistemicOriginTag`)

Every input and bundle carries an explicit `EpistemicOriginTag`:

| Tag | Meaning & Permitted Source | Allowed in `LIVE_ANALYTICAL`? | Permitted for Empirical Claims? |
|---|---|---|---|
| `OBSERVED_L1` | Point-in-time two-sided exchange quote (`0 < bid <= ask`, observed sizes/volume) with `DataOrigin.OBSERVED` and `DataQualityStatus.VALID` | **Yes** | **Yes** |
| `OBSERVED_EOD_SETTLEMENT` | NSE EOD Bhavcopy settlement (`DataOrigin.EXCHANGE_SETTLEMENT`, `SILVER` grade, `bid=None, ask=None`) | **No** (mark/OI context only; rejected as L1 fill) | **Bounded** (flagged `EOD_SETTLEMENT_NOT_L1`; requires spread modeling) |
| `ML_CALIBRATED_EMPIRICAL` | Phase 11 artifact where `ModelVersionRecord.is_synthetic_data=False`, `DataOrigin.OBSERVED in source_data_origins`, `ValidationVerdict.PASS`, `EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED`, and monitoring `overall_status != CRITICAL` | **Yes** | **Yes** |
| `DERIVED_ANALYTICS` | Deterministic calculation strictly from `OBSERVED_*` inputs (e.g., BSM Greeks, IV from L1 mid, realized HV from observed bars) | **Yes** | **Yes** |
| `THEORETICAL_BSM` | Theoretical proxy explicitly disclosed when forecast/market input is substituted (never silent) | **Warning Only** (e.g., `risk_neutral_itm_proxy` or non-ML fallback) | **No** |
| `SYNTHETIC_TEST` | Test fixtures or simulated bars (`DataOrigin.SYNTHETIC`, `is_synthetic_data=True`) | **NEVER (Hard Rejected)** | **NEVER (Hard Rejected)** |

**Weakest-Link Provenance Rule:** Any composite object (`MarketContextSnapshot`, `StrategyEvaluationMetrics`, `PortfolioImpactAssessment`, `StrategyRankingAndSelectionResult`, `StrategyExplanationReport`, `StrategyValidationReport`, `StrategyPipelineResult`) inherits `is_synthetic=True` if ANY underlying input bar, chain snapshot, regime artifact, or ML model carries `SYNTHETIC_TEST` / `is_synthetic_data=True`.

---

## 3. Data Dependency Matrix by Strategy Component

Verified against `market_data/policies.py`, `market_data/instruments.py`, `ml/registry/models.py`, and `backtesting/`:

| Component | Required Inputs | Exact Code-Aligned Freshness & Provenance Rules | Fallback Allowed? | Fail-Closed Outcome on Defect |
|---|---|---|---|---|
| **A. Market Context (`UnderlyingQuote` / Historical Bar)** | Spot price, timestamp, `DataQualityStatus`, `TradingSessionStatus`, explicit `risk_free_rate` | Intraday `LIVE_ANALYTICAL`: `freshness_config.underlying_staleness` (`StalenessPolicy.max_quote_age_seconds`, `reject_future_quotes=True`, `allow_stale_quotes=False`); `session_status == REGULAR` for live actionable signals | None (stale/halted/missing underlying blocks entire bundle) | `MarketContextStatus.BLOCKED_STALE_DATA` / `BLOCKED_SESSION_HALTED` |
| **A. Market Context (`OptionChainSnapshot` / `HistoricalOptionChainSnapshot`)** | Validated `OptionContract` legs, positive `multiplier` & `SettlementType` from `CanonicalInstrumentRecord` | Phase 7 `OptionChainSnapshot`: `valuation_timestamp <= retrieved_at <= as_of_utc`; Phase 10 `HistoricalOptionChainSnapshot`: `observation_timestamp_utc <= available_at_utc <= as_of_utc`; verified via `freshness_config.chain_staleness` (`StalenessPolicy.max_quote_age_seconds`) | None (`AngelOne` chain unavailable must never fabricate chain) | `MarketContextStatus.BLOCKED_MISSING_CHAIN` |
| **A. ML Regimes & Forecasts** | `RegimeInferenceResult`, `CalibratedForecastOutput`, `ModelVersionRecord`, `ComprehensiveWalkForwardReport`, `MonitoringReport` | `is_forward_filtered=True`; `RegimeInferenceResult.inference_timestamp_utc <= as_of_utc`; `as_of_utc - ForecastOutput.issue_timestamp_utc <= max_forecast_age_seconds`; monitoring `overall_status != CRITICAL` | Optional `THEORETICAL_PROXY_GBM` baseline in `HISTORICAL_BACKTEST`/`SYNTHETIC_RESEARCH`; **never disguised as ML forecast** | `ABSTAINED_INSUFFICIENT_EVIDENCE` / `UNVALIDATED_ML_FORECAST` |
| **C. Candidate Generator (Quote Adapter & Liquidity)** | Per-leg `HistoricalOptionQuote` + `HistoricalDataGrade`, `tick_size`, `freeze_quantity` | Two-sided positive book (`0 < bid <= ask`), relative spread $\le$ cap, whole contracts $\ge q$ | Optional `ESTIMATED_VOLUME_PARTICIPATION` only when `allow_estimated_liquidity=True` and `volume > 0` | `StrategyRejectionRecord`: `ZERO_LIQUIDITY_OR_EOD_ONLY` / `SPREAD_EXCEEDS_THRESHOLD` |
| **C/D. Fees, Taxes & Margin** | Effective-dated `VersionedFeeSchedule`, `VersionedMarginScheduleRegistry`, NSE lot sizes | `as_of_date` within `[effective_from_date, effective_to_date]`; non-`None` `SettlementType` (`MISSING_SETTLEMENT_TYPE` otherwise) | **NEVER hardcode tax rates or margin%** (`FeeScheduleError` contract preserved) | Reject run / candidate (`RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE`) |
| **G. Portfolio Overlay** | Validated Phase 9 `Portfolio`, `PortfolioMarketSnapshot`, `AlignedFactorReturns` (Historical) / `CovarianceMatrixSpec` (MC/Parametric), `PortfolioStressScenario` sequence | Existing asset coverage in `portfolio.assets` + `market_snapshot`, `leg_market_contexts` merged cleanly, encumbered collateral deducted | If `portfolio is None`, return `NOT_ASSESSED_NO_PORTFOLIO`; if portfolio passed with missing covariance/asset inputs, fail closed | `StrategyPortfolioError` or `PORTFOLIO_*_BREACH` |

---

## 4. Point-in-Time Causality & Registry Governance Enforcement

1. **Historical Causality (`CausalDataView`):**
   - Historical replay queries exclusively through `CausalDataView` (`available_at_utc <= clock_utc`).
   - Day $T$ NSE Bhavcopy files published post-close (`18:30 IST`) are strictly invisible to Day $T$ `15:25 IST` strategy generation and become causally available only on Day $T+1$.
2. **Corporate Action, Ex-Dividend & Multiplier Integrity:**
   - Contract `multiplier`, `tick_size`, `freeze_quantity`, and `SettlementType` come explicitly from `InstrumentRegistry` / `CanonicalInstrumentRecord`.
   - Unadjusted price histories crossing splits/bonuses/extraordinary dividends without verified `adjustment_factor` halt feature/target extraction cleanly (`CORPORATE_ACTION_UNVERIFIED`). Forward stock option candidates crossing scheduled ex-dividend dates trigger `EX_DIVIDEND_CARRY_BLOCKED` under `require_dividend_free_window=True` (since `core.pricing` BSM assumes $q=0$).
3. **Strict Phase 11 Registry Carry-Through (Verified Against `ml/registry/enums.py` & `ml/validation/enums.py`):**
   - `strategy/context.py` verifies `ModelVersionRecord.is_synthetic_data`, `ModelVersionRecord.lifecycle_state` (`ModelLifecycleState` values: `REGISTERED..PROMOTED..REJECTED`; note `SYNTHETIC_ONLY` is NOT a `ModelLifecycleState` member), and `ComprehensiveWalkForwardReport.verdict` & `empirical_validation_status`.
   - In `LIVE_ANALYTICAL`, a model version is accepted **only if ALL hold**:
     - `is_synthetic_data == False` and `DataOrigin.OBSERVED in source_data_origins`
     - `lifecycle_state == ModelLifecycleState.PROMOTED`
     - `validation_verdict == ValidationVerdict.PASS` (rejecting `SYNTHETIC_FIXTURE_ONLY`, `FAIL_*`, `INCONCLUSIVE_*`)
     - `empirical_validation_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED`
     - Associated `MonitoringReport` has `overall_status != MonitoringAlertSeverity.CRITICAL` and non-stale `evaluation_as_of_utc`.

---

## 5. Graceful Rejection Matrix Across Operating Modes

| Defect Condition | `SYNTHETIC_RESEARCH` | `HISTORICAL_BACKTEST` | `LIVE_ANALYTICAL` |
|---|---|---|---|
| `SYNTHETIC_TEST` data or `is_synthetic_data=True` model | **Permitted** (`bundle.is_synthetic=True`, explicit banner) | **Blocked** unless explicit `allow_synthetic_ablation=True` (stamped `SYNTHETIC_FIXTURE_ONLY`) | **Hard Rejected** (`StrategyDataProvenanceError`) |
| `CANDIDATE` / unpromoted or non-`PASS` ML model | Permitted with provenance warning banner | Permitted only for explicit ablation runs (stamped `NOT_EMPIRICALLY_VALIDATED`) | **Hard Rejected** (`UNVALIDATED_ML_FORECAST`) |
| Stale/halted/missing `OptionChainSnapshot` or `UnderlyingQuote` | Hard Rejected (`BLOCKED_*`) | Skips bar / logs `MarketContextStatus.BLOCKED_*` | Hard Rejected (`BLOCKED_STALE_DATA` / `BLOCKED_MISSING_CHAIN`) |
| Missing `VersionedFeeSchedule` or `VersionedMarginScheduleRegistry` | **Hard Rejected** | **Hard Rejected** | **Hard Rejected** |
| Single candidate violates spread, L1 liquidity, margin, or portfolio limit | Candidate moved to `rejections` (`RejectionReasonCode`) | Excluded from backtest (`RejectionReasonCode` logged) | Excluded from `recommendations`; surfaced in `rejections` |

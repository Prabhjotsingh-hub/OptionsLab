# OptionsLab ML Data Requirements, Target Registry & Point-in-Time Feature Specification

- **Document Status:** Phase 11.1 Specification + Phase 11.2 Historical OHLCV Feature Pipeline (`ml/features/`), Phase 11.3 Regimes (`ml/regimes/`), & Phase 11.4 Causal Targets (`ml/targets/` T1/T2/T3) Implemented (Option-Chain T4/T5 Targets Deferred Until Multi-Year Chain History)
- **Baseline Commit:** `21661fd379463a877882bd85f9401588f09e8931` (extended through `5529b69` & Phase 11.4)
- **Scope:** Formal forecasting target specifications, exact temporal alignment contracts, causal point-in-time feature taxonomy, anti-leakage prohibitions, and empirical data feasibility assessment for NSE underlying and derivatives markets.

---

## 1. Temporal Alignment & Causality Primitives

Every supervised observation sample $i$ created in `ml/` MUST bind explicitly to five immutable UTC timestamps before entering validation or storage:

| Timestamp Field | Symbol | Definition | Causal Invariant |
| :--- | :--- | :--- | :--- |
| **Observation Anchor** | $t_{\text{obs}}$ | End of the latest bar / settlement session included in feature calculation | $t_{\text{obs}} \le t_{\text{issue}}$ |
| **Forecast Issue Time** | $t_{\text{issue}}$ | Decision timestamp at which `SimulationClock` (or live runtime) emits prediction $\hat{y}_i$ | All feature `available_at_utc` $\le t_{\text{issue}}$ |
| **Target Window Start** | $t_{\text{start}}$ | Beginning of the tradable / realized evaluation window (post latency/execution delay) | $t_{\text{start}} \ge t_{\text{issue}}$ |
| **Target Window End** | $t_{\text{end}}$ | End of the forecast horizon $H$ | $t_{\text{end}} > t_{\text{start}}$ |
| **Label Availability Time** | $t_{\text{label}}$ | Earliest timestamp at which $y_i$ is mathematically settled and observable without revision | $t_{\text{label}} \ge t_{\text{end}}$ |

- **Feature Provenance Window:** `[t_obs - W_warmup, t_obs]`, where every input record MUST satisfy `available_at_utc <= t_issue` via `CausalDataView` (enforced by causal replay, never mixed into label overlap intervals).
- **Label Overlap Interval (`InformationInterval`):** For purging via `backtesting.validation.apply_purging_and_embargo()`, every sample maps to:
  $$\mathcal{I}_i = \left[ t_{\text{obs}}, \; t_{\text{label}} \right]$$
  covering observation generation through label settlement (satisfying Phase 10.8 `information_interval.start_utc <= observation_timestamp_utc <= label_available_at_utc <= information_interval.end_utc`). Any training observation $j$ whose interval $[t_{\text{obs}, j}, t_{\text{label}, j}]$ intersects validation/test fold $[t_{\text{val\_start}}, t_{\text{val\_end}}]$ is purged cleanly without over-purging prior expanding warmup history, and trailing post-validation embargo $\Delta_{\text{embargo}} \ge \max(H, W_{\text{autocorr}})$ is enforced before subsequent training observations.

### EOD vs. Intraday Execution Lag Rule (Critical Anti-Leakage Boundary)
- For NSE daily Bhavcopy EOD data (`market_data.historical.bhavcopy`), NSE clears/publishes official settlement and Bhavcopy files *after* 15:30 IST close (publication timestamp `available_at_utc` typically 18:00–19:30 IST = 12:30–14:00 UTC).
- Therefore, an EOD model reading Day $T$ Bhavcopy CANNOT issue a forecast executed at Day $T$ Close (15:30 IST); its earliest tradable target start $t_{\text{start}}$ is **Day $T+1$ Open** (`t_issue = Day T post-Bhavcopy publication` or `Day T+1 pre-open`, $t_{\text{start}} = \text{Open}_{T+1}$), OR if trading at Day $T$ Close 15:25 IST, Day $T$ features MUST exclude Day $T$'s final EOD Bhavcopy settlement and use only causal intraday snapshot inputs available $\le$ 15:20 IST.

---

## 2. Formal Target Registry

Each target family in `ml/targets/` must define its exact mathematical equation, execution alignment, handling rules, metrics, and structural limitations.

### Target Family T1 — Multi-Horizon Forward Log-Return (`FWD_LOG_RETURN`)
- **Tasks:** Regression ($y_t \in \mathbb{R}$) and Quantile Regression ($Q_\tau(y_t \mid x_t)$ for $\tau \in \{0.05, 0.10, 0.50, 0.90, 0.95\}$).
- **Horizons:** $H \in \{1\text{d}, 5\text{d}, 20\text{d}\}$ trading sessions (or intraday $15\text{m}, 60\text{m}$ when intraday underlying bars exist).
- **Exact Equation:**
  $$y_t^{(H)} = \ln\left(\frac{S^{\text{adj}}_{t_{\text{end}}}}{S^{\text{adj}}_{t_{\text{start}}}}\right)$$
  where $S^{\text{adj}}$ is corporate-action-adjusted underlying price (`Open_{T+1}` -> `Open_{T+1+H}` or `Close_{T+1}` -> `Close_{T+1+H}` strictly obeying `t_issue <= t_start`).
- **Missing / Gap / Outlier Rules:** If $t_{\text{start}}$ or $t_{\text{end}}$ bar is missing or $S \le 0$, drop sample from supervised training and record missingness reason (`MISSING_ENDPOINT_BAR`). No backward/forward filling of targets. Winsorize targets ONLY in loss computation during training if specified, NEVER modify holdout/evaluation targets.
- **Corporate Actions & Splits:** Raw unadjusted equity spot returns across ex-split/bonus dates produce artificial $-50\%$ jumps. Require split/bonus adjustment factor series; absent verified adjustment feeds, equity EOD return targets MUST exclude detected split events or remain restricted to cash/spot indices (`NIFTY`, `BANKNIFTY`).
- **Metrics:** Huber loss / MAE / RMSE / Out-of-Sample $R^2_{\text{OOS}}$ vs. zero-mean benchmark; Pinball (quantile) loss + empirical coverage for quantiles.
- **Known Limitations:** Equity/index conditional mean returns have notoriously low signal-to-noise ratio ($\text{SNR} \ll 1$, daily $R^2_{\text{OOS}} < 0.5\%$); overfit risk is extreme.

### Target Family T2 — Directional Move & Tail-Loss Event Classification (`DIR_UP_DOWN`, `TAIL_MOVE`)
- **Tasks:** Binary / multi-class probability estimation $p_t = P(Y_t = 1 \mid x_t)$.
- **Exact Equations:**
  - Friction-adjusted binary direction: $Y^{\text{dir}}_t = \mathbb{I}\!\left(r_t^{(H)} > \kappa_{\text{cost}}\right)$ vs. $\mathbb{I}\!\left(r_t^{(H)} < -\kappa_{\text{cost}}\right)$ (or 3-class $\{-\text{Down}, \text{Flat}, +\text{Up}\}$ thresholded around transaction friction $\kappa_{\text{cost}}$).
  - Tail event (vol-breakout / left-tail crash): $Y^{\text{tail}}_t = \mathbb{I}\!\left(r_t^{(H)} \le -k \cdot \hat{\sigma}_{\text{EWMA}, t}\right)$ (e.g., $k=2.0$) or $|r_t^{(H)}| > k \cdot \hat{\sigma}_{\text{EWMA}, t}$.
- **Overlapping Windows:** When $H > 1\text{d}$ on daily sampling, consecutive labels overlap by $H-1$ days -> mandatory purging of $[t_{\text{issue}}, t_{\text{label}}]$ plus embargo $\ge H$.
- **Metrics:** Log-loss (cross-entropy), Brier score (reliability + resolution decomposition), PR-AUC (especially for rare tail events), ROC-AUC, Expected Calibration Error (`ECE`).
- **Known Limitations:** Accuracy is misleading under class imbalance ($P(Y^{\text{tail}}=1) \approx 2\%\text{–}5\%$); uncalibrated GBDT probabilities distort downstream option sizing unless calibrated strictly inside inner folds.

### Target Family T3 — Forward Realized Volatility & Log-Variance (`FWD_REALIZED_VOL`)
- **Tasks:** Regression in log-variance domain (stabilized positivity & right-skew normalization), mapped back via bias-corrected expectation or direct variance forecast.
- **Horizons:** $H \in \{5\text{d}, 10\text{d}, 20\text{d}\}$ trading sessions.
- **Exact Equation:** Uncentered annualized realized variance over $H \ge 1$ future trading intervals starting strictly at $t_{\text{start}} \ge t_{\text{issue}}$ using corporate-action-adjusted prices $S^{\text{adj}}$ and frequency-matched annualization factor $A$ ($A=252$ for daily NSE trading sessions, or exact bars-per-year / $365$ for alternative sampling):
  $$RV^{(H)}_t = \frac{A}{H} \sum_{k=1}^{H} \left[\ln\left(\frac{S_{t_{\text{start}}+k}^{\text{adj, close}}}{S_{t_{\text{start}}+k-1}^{\text{adj, close}}}\right)\right]^2, \qquad \sigma_{\text{realized}, t}^{(H)} = \sqrt{RV^{(H)}_t}$$
  and target $y^{\text{logvar}}_t = \ln\!\left(\max(RV^{(H)}_t, \epsilon_{\text{var}})\right)$ with variance floor $\epsilon_{\text{var}} = 10^{-10}$. *(Note: Uncentered second moments avoid mean-estimation noise on short windows $H \in \{5, 10\}$ and remain defined at $H=1$; when $H \ge 20$ comparison against `core.volatility.calculate_historical_volatility` is required, log demeaned sample variance $\frac{1}{H-1}\sum (r_k - \bar{r})^2$ alongside as a companion reference, and keep single-stock targets gated on verified split/bonus adjustments.)*
- **Missing / Stale Handling:** Require $\ge 90\%$ valid non-halted sessions inside $[t_{\text{start}}, t_{\text{end}}]$ and valid boundary bars; otherwise exclude target sample.
- **Metrics:** **QLIKE** ($\frac{RV}{\widehat{RV}} - \ln\frac{RV}{\widehat{RV}} - 1$, strictly proper, scale-invariant heteroskedastic loss), MSE on $\ln(RV)$, RMSE on $\sigma$, Mincer-Zarnowitz regression calibration slope/intercept.
- **Known Limitations:** Jump-driven variance spikes violate smooth Gaussian/EWMA dynamics; intraday microstructure noise contaminates short-window intraday RV if sampled too finely (< 5 min).

### Target Family T4 — Implied Volatility Level & Skew Change (`FWD_ATM_IV_CHANGE`, `FWD_SKEW_CHANGE`)
- **Data Dependency Gate:** **REQUIRES historical option chain archive** (either ingested daily EOD NSE Bhavcopy + verified risk-free rate + dividend inputs to reconstruct IV via `core.volatility.calculate_implied_volatility`, OR accumulated live Upstox option chain snapshots). **Blocked cleanly when absent.**
- **Exact Equations (Constant-Maturity / Roll-Consistent):**
  - Select nearest clean liquid expiry $\ge 7$ DTE (e.g., 30-day constant-maturity interpolation across two adjacent expiries $\sigma_{\text{ATM}, 30\text{d}}(t)$ ONLY when both expiries pass spread/volume/convergence filters, OR fixed-expiry $\Delta\text{IV}$ tracked on the *same* contract tuple $(K, T_{\text{exp}})$ across $[t_{\text{start}}, t_{\text{end}}]$ to eliminate expiry-roll jumps!).
  - Fixed-contract change: $\Delta \sigma_{\text{IV}, t}^{(H)}(K, T_{\text{exp}}) = \hat{\sigma}_{\text{IV}}(t_{\text{end}}; K, T_{\text{exp}}) - \hat{\sigma}_{\text{IV}}(t_{\text{start}}; K, T_{\text{exp}})$ requiring $T_{\text{exp}} - t_{\text{end}} \ge 3$ calendar days.
  - 25-delta / fixed-moneyness skew change: $\Delta \text{Skew}_t^{(H)} = \text{Skew}(t_{\text{end}}) - \text{Skew}(t_{\text{start}})$ where $\text{Skew}(t) = \sigma_{\text{IV}}(t; \ln(S/K)=+0.05) - \sigma_{\text{IV}}(t; \ln(S/K)=-0.05)$ (noting Phase 6 decision `log_moneyness = ln(S/K)` where OTM puts have $K < S \implies \ln(S/K) > 0$).
- **Expiry-Roll Rule:** NEVER difference an expiring front-month series on day $T$ against next-month series on day $T+1$ as a single $\Delta \text{IV}$ observation!
- **Metrics:** MAE (in vol points), RMSE, directional hit rate, Huber loss.
- **Known Limitations:** Bhavcopy settlement prices lack synchronous spot and bid/ask quotes (`bid=None, ask=None`), introducing settlement-timing basis noise into reconstructed IV.

### Target Family T5 — Variance Risk Premium (`VRP_HARVEST`) & Strategy / Risk-Tail Outcomes (`FWD_STRAT_PNL`, `FWD_DRAWDOWN_ALERT`)
- **Definitions:**
  - **Ex-Post Variance Risk Premium (clearly signed):** $\text{VRP}_t^{(H)} = IV_{\text{ATM}, t}^2 - RV_t^{(H)}$ (variance units; positive when implied variance at $t_{\text{issue}}$ exceeds subsequently realized variance over $[t_{\text{start}}, t_{\text{end}}]$) or volatility spread $IV_{\text{ATM}, t} - \sigma_{\text{realized}, t}^{(H)}$. Note: `IV` MUST be measured at $t_{\text{obs}} \le t_{\text{issue}}$ while `RV` is strictly forward over $[t_{\text{start}}, t_{\text{end}}]$.
  - **Strategy Outcome / Hedge Efficacy:** Simulated net mark-to-market return (after Phase 10.5 fee schedule & slippage) of a rules-based defined-risk structure (e.g., short delta-hedged straddle or iron condor over $H$) replayed through `backtesting/` 4-ledger accounting.
  - **Risk Tail Classification:** Realized $1\text{-day}$ or $5\text{-day}$ portfolio loss exceeding forecasted parametric/historical VaR (`RealizedLossRecord.realized_loss > RiskForecastRecord.var_amount`).
- **Known Limitations:** Option strategy PnL targets depend heavily on assumed execution slippage and Bhavcopy settlement vs. intraday fill feasibility; strictly requires Phase 10.5 friction sweep sensitivity checks.

---

## 3. Point-in-Time Causal Feature Pipeline & In-Fold Fitting Boundary

### Strict Two-Stage Feature Separation
1. **Stateless Causal Transformations (`ml/features/`):** Computed observation-by-observation using strictly trailing causal windows $[t_{\text{obs}} - W, t_{\text{obs}}]$ queried from `CausalDataView`:
   - Zero cross-sample statistics.
   - Zero lookahead windows.
   - Explicit `warmup_bars` requirement: any row with incomplete warmup emits missing status (NO zero-padding!).
2. **Stateful Parameterized Transformations (`ml/training/`):** Parameters estimated strictly from training split $\mathcal{D}_{\text{train}}^{(k)}$ inside fold $k$, then applied frozen to validation/test $\mathcal{D}_{\text{val}}^{(k)}$ and holdout:
   - Winsorization bounds ($[q_{0.005}, q_{0.995}]$)
   - Robust centering/scaling (median/IQR or mean/std)
   - Variance/covariance matrices for OOD Mahalanobis distance
   - Discretization bin edges / target encodings / probability calibrators (Platt / Isotonic)

---

## 4. Complete Feature Taxonomy (All 11 Families)

| # | Family | Candidate Indicators & Formulas | Lookback / Warmup | Feasibility Today |
| :--- | :--- | :--- | :--- | :--- |
| **F1** | **Underlying Price & Return** | Log returns $r_{1\text{d}}, r_{5\text{d}}, r_{20\text{d}}, r_{60\text{d}}$; realized skewness & excess kurtosis ($60\text{d}$); rolling drawdown from trailing $60\text{d}$ peak; gap ratio $\ln(O_t/C_{t-1})$; momentum ratio $\mu_{20}/\sigma_{20}$. | Lookback: 1–252d<br>Warmup: 60d (252d for yearly peak) | **YES** (Upstox/SmartAPI/Bhavcopy underlying OHLCV) |
| **F2** | **Realized Volatility Estimators** | Close-to-close RV ($5\text{d}, 10\text{d}, 20\text{d}, 60\text{d}$ via `core.volatility`); EWMA volatility ($\lambda = 0.94$ & $\lambda = 0.97$); Parkinson: $\frac{1}{4\ln 2}(\ln(H/L))^2$; Garman-Klass: $\frac{1}{2}(\ln(H/L))^2 - (2\ln 2 - 1)(\ln(C/O))^2$; Yang-Zhang (overnight + open-close + Rogers-Satchell); Volatility-of-Volatility ($\text{std}(RV_{5\text{d}})$ over $60\text{d}$); VoV ratio $RV_{5\text{d}}/RV_{60\text{d}}$. *(Require $O,H,L,C>0$, $H \ge \max(O,C) \ge \min(O,C) \ge L$, else fail/fallback.)* | Lookback: 5–90d<br>Warmup: 60d | **YES** (OHLC bars; EOD & intraday) |
| **F3** | **Implied Volatility & Surface Structure** | ATM IV ($7\text{d}, 30\text{d}, 60\text{d}$), 25-delta/fixed-moneyness risk reversal & butterfly convexity, term-structure slope $\text{IV}_{\text{far}} - \text{IV}_{\text{near}}$, surface wing curvature from `core.volatility.build_volatility_smile` / `calculate_volatility_skew` / `build_volatility_surface`. | Lookback: point-in-time + 5–60d deltas<br>Warmup: 20d | **PARTIAL / CONDITIONAL** (Live Upstox forward capture OR EOD Bhavcopy reconstructed IV with r/q inputs) |
| **F4** | **Volatility Risk Premium (VRP)** | Trailing realized vs implied spread: $\text{IV}^2_{t,\tau} - RV_{t, \text{trailing}\;\tau}$ and $\text{IV}_{t,\tau} / \sigma_{t,\text{trailing}\;\tau}$; 20d z-score of spread. *(Strictly trailing RV $\le t_{\text{obs}}$, NEVER forward RV!)* | Lookback: 20–60d<br>Warmup: 60d | **PARTIAL / CONDITIONAL** (Requires F3 option IV) |
| **F5** | **Option-Chain Microstructure** | Call/Put Volume ratio, Call/Put OI ratio, Net OI change near ATM strikes ($\pm 5\%$), Max-OI concentration strikes relative to spot, relative OI turnover ($\text{Vol}/\text{OI}$). *(Bhavcopy carries Volume & OI; excludes bid-ask spread.)* | Lookback: 1–20d<br>Warmup: 5d | **PARTIAL** (EOD Bhavcopy carries Volume/OI; intraday order flow missing) |
| **F6** | **Liquidity & Execution Friction** | Quoted bid-ask spread $(A-B)/\text{Mid}$, L1 depth imbalance $(Q_b-Q_a)/(Q_b+Q_a)$, Amihud illiquidity $|r_t|/\text{Turnover}_t$, zero-volume bar ratio. *(Amihud & zero-vol feasible on EOD; bid-ask spread requires L1 quotes.)* | Lookback: 1–20d<br>Warmup: 20d | **NO for historical L1 spreads**; **PARTIAL** for turnover-based proxies |
| **F7** | **Greeks & Dealer Positioning Proxies** | Chain-level aggregate Gamma proxy ($\sum \text{OI}_k \cdot \Gamma_k$ using `core.greeks`), Charm/Vanna flow proxies, net Vega concentration, Pin-risk distance $\min_k |S_t - K_k|/S_t$ weighted by front-expiry OI. | Point-in-time + 1–5d delta<br>Warmup: 5d | **PARTIAL / CONDITIONAL** (Requires reconstructed IV + `core.greeks`) |
| **F8** | **Term Structure & Calendar Effects** | Calendar days to front/next NSE weekly & monthly expiry (`HistoricalExchangeCalendar`), business days to expiry, expiry-day indicator, holiday-gap day count ($t_{\text{next\_session}} - t_{\text{obs}}$), day-of-week cyclical sin/cos encoding, RBI policy / quarterly earnings window flags *(ONLY if causal verified event calendar is ingested)*. | Point-in-time deterministic calendar | **YES** (Calendar DTE & holiday spacing; corporate earnings calendar NOT currently ingested) |
| **F9** | **Cross-Asset & Macro** | India VIX level/change, US VIX, USD/INR returns, 10Y G-Sec / RBI repo / MIBOR rate level & term spread, NIFTY vs BANKNIFTY realized correlation ($20\text{d}$). | Lookback: 1–60d<br>Warmup: 60d | **NO / REQUIRES EXTERNAL FEED** (Except NIFTY/BANKNIFTY correlation if both ingested) |
| **F10** | **Causal Regime Features** | Lagged causal regime probabilities $P(S_t = k \mid y_{1:t})$ (forward-filtered ONLY!), regime persistence duration $d_t$, Shannon regime entropy $H_t = -\sum_k p_{t,k}\ln p_{t,k}$, distance to rule-based volatility thresholds. | Lookback: filtered history $\le t_{\text{obs}}$<br>Warmup: $\ge 120\text{d}$ | **YES** (for price/RV-driven regimes once underlying history exists) |
| **F11** | **Intraday Session Dynamics** | First-30m / last-30m realized variance share, intraday-to-close overnight variance ratio, intraday VWAP deviation $(C_t - \text{VWAP}_t)/\sigma_t$, volume clock intensity vs trailing 20d time-of-day median volume profile (computed strictly from prior 20 days at same TOD bucket!). | Lookback: 1–20 prior sessions<br>Warmup: 20 sessions | **PARTIAL** (Upstox V3 / SmartAPI short/medium intraday bars; subject to broker lookback caps) |

---

## 5. Explicit Anti-Leakage Bans (Hard Engineering Prohibitions)

The following practices are **permanently banned** from `ml/` and enforced via code review and AST/property tests:

1. **Zero Full-Sample Normalization:** Never compute global mean/std/median/IQR/min-max/winsorization bounds across the entire dataset before walk-forward splitting.
2. **Zero Smoothed Latent States in Features:** Never feed forward-backward HMM smoothed posteriors $\gamma_t = P(S_t \mid y_{1:T})$, full-sample K-means/GMM centroids, or HP-filtered trends into historical training features or predictions.
3. **Zero Post-Close Timing Leakage:** Never use Day $T$ official NSE Bhavcopy EOD `CLOSE`, `SETTLE_PR`, or `OPEN_INT` to forecast a trade/target starting at Day $T$ Close `15:30 IST` (execution occurs before Bhavcopy publication!).
4. **Zero Interpolated Future Chain Stitching:** Never forward/backward-fill missing option quotes across future timestamps or construct splines using future strikes/expiries.
5. **Zero Unpurged Overlapping Targets:** Never keep training rows whose `[t_issue, t_label]` interval intersects any validation/test fold.
6. **Zero Feature-Selection Leakage:** Never run mutual-information screening, SHAP pruning, LASSO ranking, or correlation filtering outside the training fold loop (nor on the locked holdout set).
7. **Zero Survivorship & Delisted-Symbol Bias:** Universe membership at $t_{\text{issue}}$ MUST reflect active instruments from `CausalDataView.get_instrument_versions(as_of_utc=t_issue)` / NSE F&O inclusion history, not today's surviving constituent list.

---

## 6. Data Availability & Market Reality Feasibility Matrix (Verified Against Repository)

An honest audit of the current OptionsLab codebase (`market_data/`, `core/`, `backtesting/`) establishes exact ground-truth readiness. **No unavailable historical feed is assumed or fabricated.**

| Data Category | Repository Reality Verified at `21661fd` | Quality / Limitations | What Phase 11 Can Build Immediately (Once Multi-Year History Ingested) | What Remains Gated / Blocked Until External Ingestion |
| :--- | :--- | :--- | :--- | :--- |
| **1. Underlying Daily OHLCV (Indices & Equities)** | `Upstox` V3 historical candle + `Angel One` SmartAPI `getCandleData` + `HistoricalRepository` (`SQLite`/`Jsonl`) + `MockHistoricalDataProvider`. | Broker historical endpoints have per-request range limits and active-instrument coverage; requires corporate action splits/dividends for single stocks; indices (`NIFTY`, `BANKNIFTY`) avoid split distortion. | **Feasible:** T1 forward returns (indices), T2 tail/direction classification, T3 forward RV, F1/F2/F8/F10 features, causal volatility regimes. | Single-stock return models require external split/bonus/dividend corporate-action feed. |
| **2. Historical Expired NSE Option Chains (EOD)** | `market_data/historical/bhavcopy.py` parses Legacy & UDiFF NSE F&O Bhavcopy CSVs. | **Zero L1 bid/ask quotes (`bid=None, ask=None`)**; **`observed_implied_volatility=None`**; `SILVER` grade (`EXCHANGE_SETTLEMENT`); settlement price timing differs slightly from 15:30 cash close; repository stores schema/parsers, NOT bundled multi-year CSV files. | **Feasible with external NSE Bhavcopy CSV archive + explicit $r/q$ inputs:** Reconstructed EOD IV via `core.volatility` (flagged `SYNTHETIC_THEORETICAL`), F3/F4/F5/F7/T4/T5 EOD models & Phase 10 accounting replay. | Synchronous cash-close alignment for exact intraday arbitrage; real historical bid-ask spread friction (must use parametric Phase 10.5 friction sweeps). |
| **3. Live Active NSE Option Chains & Tick Streams** | `Upstox` `/v2/option/chain` + WebSocket binary/JSON feeds + `Angel One` WebSocket streaming. | **Live/active contracts only**; Angel One has **no** REST historical option-chain endpoint (`ProviderUnavailableError`). Multi-year expired L1 tick/chain history cannot be pulled from broker REST APIs. | **Feasible only via forward archival recording:** Scheduled daily/intraday snapshot persistence into `HistoricalRepository` builds a proprietary L1 archive going forward. | Multi-year backtests of L1 spread forecasting, intraday option microstructure, or dealer order-book models (F6 L1 spreads, tick imbalance). |
| **4. Underlying Intraday OHLCV (1m / 5m / 15m)** | `Upstox` V3 & `Angel One` SmartAPI intraday candles (1m–1d; SmartAPI rejects `1wk`/`1mo`). | Subject to broker rolling retention caps (typically months to a few years for 1m, not multi-decade). Missing historical trading-halt flags except zero-volume detection. | **Short-horizon intraday RV & session features (F11)** over available broker lookback window. | Multi-regime 10-year intraday backtesting unless external vendor tick/bar archives (NSE Data / GlobalDatafeeds / TrueData) are purchased and ingested. |
| **5. Risk-Free Curve, Dividends, Macro, Cross-Asset, Corporate Events** | Fixed scalar/input `Decimal` rates in `MarketParameters` & `app` settings; `HistoricalExchangeCalendar` configurable NSE sessions. | **No automated RBI T-Bill/MIBOR/FBIL curve fetcher, no dividend-yield history, no India VIX / USDINR / macro fetcher, no historical NSE holiday/earnings/RBI event feed.** | Configurable constant/manual curve fixtures for EOD IV reconstruction & calendar DTE features. | F9 macro/cross-asset models and regime-event dummies until dedicated external adapters & causal publication-time rules (`available_at_utc`) are implemented. |

# OptionsLab Phase 10.6 — Four-Ledger Accounting, Margin & Settlement Audit Report

**Stage:** Phase 10.6 (`backtesting/accounting/`)  
**Baseline Commit:** `697e6e5bf845d18cf69ce9e30d162da9fd7d761b` (`master` synchronized with `origin/main`)  
**Scope:** Four-ledger accounting (`OrderFillLedger`, `TradeLedger`, `PositionLedger`, `CashMarginLedger`), FIFO/`SPECIFIC_LOT` matching, causal MTM valuation, versioned research margin & breach policies, `CASH`/`PHYSICAL` expiry settlement, six-pair cross-ledger reconciler, JSONL/`.jsonl.gz` journal persistence & crash-recovery replay, and Phase 9 `Portfolio` adapter.  

---

## 1. Independent Audit 1 — Code-Level Review & Remediation

Audit 1 inspected every module across `backtesting/accounting/` (`_common.py`, `enums.py`, `exceptions.py`, `models.py`, `lots.py`, `valuation.py`, `margin.py`, `settlement.py`, `ledgers.py`, `reconciliation.py`, `persistence.py`) against the Phase 10.6 technical design (`phase106_accounting_design_report.md`) and executed adversarial tests under trapped caller `Decimal` contexts (`prec=4`, `Inexact=True`, `FloatOperation=True`).

### Findings & Remediations

| ID | Severity | Component | Finding Summary | Remediation Applied |
| :--- | :--- | :--- | :--- | :--- |
| **A1-M01** | Medium | `lots.py` | Sub-paise 3-decimal fee amounts (e.g., `0.006`) rounded via `quantize_paise` during 999/1000 partial close or reversal could exceed remaining lot fee (`0.01 > 0.006`), causing negative `remaining_entry_fee_allocated` / `reversal_fee`. | Clamped both `total_close_fee_pool` (`min(clean_fee, quantize_paise(...))`) and `open_fee_alloc` (`min(lot.remaining_entry_fee_allocated, quantize_paise(...))`), guaranteeing non-negative fees and zero fee conservation drift. |
| **A1-M02** | Medium | `ledgers.py` | Unary `Decimal` negation (`-fill.gross_notional_value`, `-fill.fee_breakdown.total_charges`, `-rec.settlement_fee_and_tax`) and `sum()` in `ingest_execution_report` / `settle_contract_expiry` executed outside `isolated_accounting_decimal_context()`, triggering `decimal.Inexact` when caller trapped `prec=4`. | Wrapped fill cash ledger postings, FIFO matching, and settlement cash/fee postings inside `with isolated_accounting_decimal_context():`. Verified via dirty caller context test (`prec=4`, `Inexact=True`, `FloatOperation=True`). |
| **A1-M03** | Medium | `margin.py` | Explicit `phase9_stress_worst_loss` floor was silently skipped unless `model_kind == PHASE9_STRESS_SCENARIO_MARGIN`, and duplicate contracts appearing across multiple `spread_groups` could double-reduce initial margin. | Enforced `phase9_stress_worst_loss` whenever provided, raised `AccountingValidationError` if `PHASE9_STRESS_SCENARIO_MARGIN` omits `phase9_stress_worst_loss`, and rejected overlapping `spread_groups` instrument memberships. |
| **A1-M04** | Medium | `ledgers.py` | Partial fills during `AUTO_SQUARE_OFF_PRE_EXPIRY` (`remaining_quantity > 0`) could wrongly record terminal `AUTO_SQUARED_OFF_PRE_EXPIRY`, blocking cleanup of remaining open contracts and violating `EXPIRY_TO_POSITION`. | Checked `rep.order_state.remaining_quantity > 0`; ingested partial fills while recording `UNSETTLED_MISSING_PRICE` so remaining open quantity settles via T+1 auction cleanly. |
| **A1-M05** | Low | `valuation.py`, `settlement.py`, `ledgers.py` | `evaluate_position_mark` accepted direct `as_of_utc` without explicit UTC normalization (`validate_accounting_utc`); physical delivery fee in `settlement.py` used `.quantize(Decimal("0.01"))` rather than `quantize_paise()`; `ledgers.py:1775` exceeded 100 chars (`E501`). | Normalized `as_of_utc = validate_accounting_utc(as_of_utc, "as_of_utc")` on entry, unified fee rounding with `quantize_paise()`, and wrapped long log/description string cleanly. |

All Audit 1 findings (M-01..M-04, L-01) are **CLOSED** and verified by dedicated regression tests in `TestAudit1AndAudit2AccountingOracles`.

---

## 2. Independent Audit 2 — Hand-Calculated Mathematical Oracles & Reconciler Integrity

Audit 2 performed independent analytical derivations across multi-lot long/short sequences, fractional fee tails, short-option equity neutrality, exercise STT statutory charges, expiry worthlessness/assignment, and cross-ledger tamper injection:

1. **Multi-Lot Long FIFO & Partial Close Oracle:** Buy 2 @ ₹100 (fee ₹40) + Buy 3 @ ₹120 (fee ₹60) -> Sell 3 @ ₹150 (fee ₹60) under multiplier 50. Independently derived gross realized P&L = `₹6,500`, allocated fees = `₹120`, net realized P&L = `₹6,380`, remaining Lot 2 = `2 @ ₹120` with `₹40` unallocated fee, final equity at mark ₹160 = `₹510,340` (`== Cash ₹494,340 + MktVal ₹16,000`). Exact match.
2. **Multi-Lot Short FIFO & OTM Worthless Expiry Oracle:** Sell 4 @ ₹200 (fee ₹40) + Sell 2 @ ₹180 (fee ₹20) -> Buy 5 @ ₹160 (fee ₹50) -> Remaining Short 1 @ ₹180 expires OTM at spot `21,500` (`K=22,000` CALL). Independently derived gross realized = `₹18,000`, fees = `₹110`, net realized = `₹17,890`, final equity = `₹517,890`. Exact match.
3. **1/3 Non-Terminating Fee Conservation Oracle:** 3 contracts bought for total fee `₹10.00` closed 1 unit at a time absorb rounding remainder cleanly on the final closing slice so `sum(allocated) == ₹10.00` with `0` remainder drift. Exact match.
4. **Short-Option Equity Neutrality Oracle:** Selling options credits `cash_balance` (`+gross - fee`) and deducts `-gross` in `options_market_value`, holding `equity_after == equity_before - fee` invariant.
5. **Phase 9 `Portfolio` Adapter Oracle:** Verified `FourLedgerAccountant.to_core_portfolio()` + `core.portfolio_risk.value_portfolio()` reproduces identical `total_equity_base == accountant.total_equity` with zero double-counting of `OptionPosition.net_initial_cash_flow`.
6. **AST Dependency Purity & Static Verification:** Verified zero binary `float` literals, zero `datetime.now()` calls, and zero forbidden external/DB/vector imports (`sqlite3`, `numpy`, `scipy`, `pandas`, `httpx`, `random`, etc.) across all modules in `backtesting/`.

---

## 3. Known Limitations & Explicit Boundaries

1. **Research Margin Model Disclaimer:** `compute_margin_requirement()` implements parameterized research formulas (`CONFIGURED_RESEARCH_SHORT_NOTIONAL`, `DEFINED_RISK_SPREAD_CAP`, and optional `PHASE9_STRESS_SCENARIO_MARGIN` floor hooks) and explicitly emits `ASSUMED_RESEARCH_MARGIN_MODEL`; it does not implement proprietary exchange SPAN + ELM risk arrays.
2. **Physical Equity Delivery Representation:** Options with `SettlementType.PHYSICAL` held through ITM expiration represent assignment via cash settlement or pre-expiry square-off (`PHYSICAL_DELIVERY_T1_CASH_REPRESENTATION` warning) rather than opening an underlying spot-equity ledger (spot equity holdings belong outside option contracts).
3. **Causality Metadata Dependence:** Causal MTM and settlement spot checks enforce `available_at_utc <= as_of_utc` on supplied repository data; accuracy depends on upstream market-data timestamps.

---

## 4. Verification Summary

- `tests/unit/test_backtesting_accounting.py`: 15/15 passed, 85% combined branch coverage across `backtesting/accounting/**` (81%+ across core ledgers/lots/margin/reconciliation/settlement).
- Static checks: `ruff check .`, `ruff format --check .`, `mypy --strict backtesting tests/unit/test_backtesting_accounting.py` all passed with 0 errors.

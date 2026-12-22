# OptionsLab — Phase 10.5 Historical Execution Simulator & Versioned Fee Schedule Audit Report

**Stage:** Phase 10.5  
**Baseline Commit:** `4631f3f90e98d25a0f2feeebfd3323fbd60d0870` (`master == origin/main`)  
**Scope:** `backtesting/__init__.py`, `backtesting/execution/` (`__init__.py`, `enums.py`, `exceptions.py`, `_common.py`, `fees.py`, `models.py`, `liquidity.py`, `pricing.py`, `lifecycle.py`, `simulator.py`, `multileg.py`, `reporting.py`), `docs/EXECUTION_MODEL.md`, `docs/BACKTESTING_ARCHITECTURE.md`, `docs/HISTORICAL_DATA_REQUIREMENTS.md`, `docs/reports/phase105_execution_design_report.md`, minimal export-subset update in `tests/unit/test_backtesting_event_engine.py`, and `tests/unit/test_backtesting_execution.py`. Zero modifications to `core/` (`ADR-003`), Phase 1–10.3 modules, or portfolio ledgers (Phase 10.6).

---

## 1. Independent Audit #1

Inspected all `backtesting/execution/` modules across pure-Decimal arithmetic, caller Decimal trap isolation, Pydantic v2 deep immutability, EOD Bhavcopy non-L1 provenance, order lifecycle transitions, freeze slicing, multi-leg package scaling, and fee component segregation:

| ID | Severity | Location | Finding | Remediation & Regression Coverage |
| :-: | :-: | :--- | :--- | :--- |
| **A1-H01** | **High** | `backtesting/execution/_common.py` | `isolated_execution_decimal_context()` inherited caller `Inexact`, `FloatOperation`, `Rounded`, `Clamped`, `Subnormal`, and `Underflow` traps from `localcontext()`, raising `decimal.Inexact` during `quantize()` fee rounding under strict caller Decimal traps, while `prec = 1_020` caused irrational roots/divisions (`sqrt`, ratio `2/3`) to exceed `MAX_DECIMAL_SIGNIFICAND_DIGITS = 1_000`. | Explicitly configured `EXECUTION_CALCULATION_PRECISION = 64` and reset non-fatal traps (`Inexact`, `Rounded`, `Clamped`, `Subnormal`, `Underflow`, `FloatOperation = False`) while keeping `InvalidOperation`, `Overflow`, and `DivisionByZero = True`. Verified under caller `prec=4, traps=[Inexact, FloatOperation]`. |
| **A1-H02** | **High** | `backtesting/execution/liquidity.py` | `can_use_assumed_cap` excluded one-sided SELL quotes (`bid=None, ask>0`) even when both `allow_one_sided_sell_haircut=True` and `allow_assumed_liquidity=True`, blocking conservative one-sided sell haircuts without estimated volume. | Updated `can_use_assumed_cap` to permit one-sided SELL haircut books when `allow_one_sided_sell_haircut` and `allow_assumed_liquidity` are both enabled. Verified in `test_eod_bhavcopy_one_sided_book_ohlcv_and_freeze_slicing`. |
| **A1-M01** | **Medium** | `backtesting/execution/liquidity.py` | Under `DepthOverflowPolicy.PARTIAL_FILL_AND_CARRY_OR_CANCEL`, enabling `allow_estimated_liquidity=True` allowed `evaluate_quote_liquidity` to exceed visible L1 depth (`max(eff_l1, volume_cap)`) and mislabeled walked volume depth as `OBSERVED_L1_SIZE`. | Restricted beyond-L1 expansion strictly to `DepthOverflowPolicy.WALK_DEPTH_IMPACT` with `volume_cap > eff_l1`, classifying such expanded liquidity as `ESTIMATED_VOLUME_PARTICIPATION` while preserving `l1_depth_quantity`. Verified in `test_audit1_liquidity_caps_freeze_recovery_and_multileg_guards`. |
| **A1-M02** | **Medium** | `backtesting/execution/multileg.py` | `SIMULTANEOUS_PACKAGE` lacked guards against duplicate `(canonical_instrument_id, side)` legs (which double-counted shared L1 depth) and contradicting `TimeInForce.FOK` + `COMMON_RATIO_PRO_RATA` configurations. | Added explicit rejection (`MultiLegExecutionError`) for duplicate `(canonical_instrument_id, side)` legs and `FOK + COMMON_RATIO_PRO_RATA` in `execute_multileg_package()`. Verified with regression tests. |
| **A1-M03** | **Medium** | `backtesting/execution/simulator.py` | Fixed pre-computed `slice_caps` tails (`(40, 40, 10)`) stranded unfilled capacity if an earlier child slice partially filled (`20 < 40`) while subsequent evaluation bars held full `freeze_quantity` depth. | Switched multi-bar freeze execution to dynamically target `min(remaining_quantity, freeze_quantity)` per evaluation slice while enforcing `MAX_CHILD_SLICES_PER_ORDER`. Verified `[20, 40, 30]` dynamic fill recovery for 90-lot order. |
| **A1-M04** | **Medium** | `backtesting/execution/simulator.py` | EOD Bhavcopy quotes (`DataOrigin.EXCHANGE_SETTLEMENT`, missing `bid`/`ask`) returned `QUALITY_GRADE_REJECTED` under default `min_execution_grade=GOLD` before reporting `EOD_SETTLEMENT_NOT_L1`, and one-sided books without settlement price similarly masked `ONE_SIDED_BOOK_UNFILLABLE`. | Ordered EOD non-L1 and unfillable one-sided book classification cleanly prior to grade-minimum comparison (while unconditionally rejecting `HistoricalDataGrade.REJECTED` first). Verified both rejection reasons explicitly. |
| **A1-L01** | **Low** | `backtesting/execution/models.py`, `fees.py` | `MappingProxyType`-frozen `metadata` and `component_statuses` emitted Pydantic `UserWarning` serialization notices when dumped. | Added clean `@field_serializer` methods converting `MappingProxyType` views to plain dicts cleanly; zero pytest warnings remain. |

---

## 2. Independent Audit #2

Performed a second independent source-level and mathematical audit from adversarial angles (`SequentialLegOrdering.ILLIQUID_FIRST` probing, currency mismatch defense between contract and quote/bar, zero brokerage caps, cancel-vs-fill boundary ties, and multi-leg rational cross-multiplication):

| ID | Severity | Location | Finding | Remediation & Regression Coverage |
| :-: | :-: | :--- | :--- | :--- |
| **A2-H01** | **High** | `backtesting/execution/multileg.py` | `_sequential_sort_key(..., SequentialLegOrdering.ILLIQUID_FIRST)` sorted legs by `probe.order_state.cumulative_filled_quantity` (capped at `order.quantity`), making small multi-leg orders (`qty = 2`) tie on depth even when one leg had `depth = 25` and the other `depth = 4`. | Updated `ILLIQUID_FIRST` to inspect uncapped available liquidity via `evaluate_quote_liquidity(..., requested_quantity=Decimal("1000000000"))` on the latest causal quote, ordering strictly smallest book liquidity first regardless of `order.quantity`. Verified across all four `SequentialLegOrdering` modes in `test_audit2_independent_math_multileg_orderings_and_currency_guards`. |
| **A2-M01** | **Medium** | `backtesting/execution/simulator.py` | `_evaluate_quote_step()` and `_evaluate_bar_step()` relied solely on `_check_contract_tradable` currency checks without verifying `quote.currency == order.currency` and `bar.currency == order.currency`. | Added explicit `CURRENCY_MISMATCH` guards on both quote and bar evaluations inside `simulator.py`. Verified via mismatched USD quote against INR contract test. |
| **A2-M02** | **Medium** | `backtesting/execution/fees.py` | Zero brokerage caps (`brokerage_max_per_order = Decimal("0")` on initial fill) labeled zero brokerage `COMPUTED` instead of `EXPLICITLY_EXEMPT_OR_ZERO`. | Simplified final zero check in `_compute_brokerage_component()` (`if rounded_brok == _ZERO: EXPLICITLY_EXEMPT_OR_ZERO`). Verified via zero-cap regression test. |

- **Audit #2 Final Verdict:** **Zero unresolved Critical, High, Medium, or Low findings.**

---

## 3. Verification Summary

- `.\.venv\Scripts\ruff.exe check .`: Passed (`All checks passed!`)
- `.\.venv\Scripts\ruff.exe format --check .`: Passed (`196 files already formatted`)
- `.\.venv\Scripts\mypy.exe .` & `.\.venv\Scripts\mypy.exe --strict .`: Passed (`164 source files`)
- `.\.venv\Scripts\mypy.exe --strict backtesting`: Passed (`22 source files`)
- `git diff --check`: Passed (zero whitespace/conflict errors)
- `.\.venv\Scripts\python.exe -m pytest -v --cov=backtesting.execution --cov-branch --cov-report=term-missing tests\unit\test_backtesting_execution.py tests\unit\test_backtesting_event_engine.py`: `27 passed` (`84%` `backtesting.execution` branch coverage)
- `.\.venv\Scripts\python.exe -m pytest -q --cov=core --cov=market_data --cov=backtesting --cov-branch --cov-report=term-missing`: **`915 passed`** in `440.81s` (`87%` combined `core` + `market_data` + `backtesting` branch coverage, zero failures)


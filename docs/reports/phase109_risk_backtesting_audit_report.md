# OptionsLab Phase 10.9 — Independent Source-Level Audit Report

**Scope:** `backtesting/risk_validation/`, `backtesting/__init__.py`, `tests/unit/test_backtesting_risk_validation.py`  
**Baseline Commit:** `6229f7c0161b9dfb631bfdefc57c4d32e8a1f03d`  
**Core Boundary:** Zero modifications to `core/`, Phases 1–10.8 preserved.

---

## 1. Stage 8 — Audit 1 Findings & Remediations

| ID | Severity | Finding | Remediation & Verification |
|---|---|---|---|
| **A1-01** | Medium | `classify_basel_traffic_light` generalized non-(250, 99%) cutoff checked `p_lt < 0.95` instead of `p_le < 0.95`, diverging by 1 breach from `green_max_breaches`/`yellow_max_breaches` and official cumulative binomial rule $P(\text{Bin}(N, p) \le x)$. | Updated threshold check in `var_tests.py` to test `p_le < _GREEN_CUTOFF` and `p_le < _RED_CUTOFF`; verified exact boundary alignment with `green_max_breaches` and `yellow_max_breaches` via parameterized oracle assertions. |
| **A1-02** | Medium | `evaluate_walk_forward_risk_validation` checked adjacent-pair `fold_pairs[i-1].target_end_utc` when constructing `fold_series` rather than running `max_end`, potentially missing variable-duration nested overlaps inside a fold, and lacked upfront duplicate `fold_id` check before calling Phase 10.8 FDR. | Replaced with running `fold_max_end` check matching `alignment.py`, and added upfront `seen_fold_ids` check raising `RiskAlignmentError`; verified with nested interval & duplicate `fold_id` regression tests. |
| **A1-03** | Medium | Centered empirical unstudentized bootstrap for `AcerbiSzekelyZ2` on sparse tails (`M=5` out of `N=100`) suffered power loss from alternative-hypothesis variance inflation and single-ULP drift in `1 - sum(L/ES)/M`. | Separated `z1` and `z2` mean calculation as `1 - sum(ratios)/M` (exact zero on symmetric repeating tails) and applied centered studentized bootstrap (`use_studentized=True` when sample variance $> 0$); verified exact calibration and underestimation detection oracles. |
| **A1-04** | Low | Remaining defensive boundary branches in `_common.py`, `alignment.py`, and `reporting.py` needed explicit tests. | Added `TestDefensiveGuardsAndCoverage` verifying oversized-precision Decimal limits, stale outcomes under quarantine, duplicate outcome windows, corrupted JSON/missing files, and mismatched comparison inputs. |

---

## 2. Stage 9 — Fresh Independent Re-Audit & Mathematical Oracles

Re-inspection of all 10 `backtesting/risk_validation/` source files and independent oracle checks confirmed:
1. **Exact Survival Functions:** `chi2_df1_survival` (`2 * Phi(-sqrt(x))`) and `chi2_df2_survival` (`exp(-x / 2)`) match independent mathematical reference values to `< 1e-12` with zero `float`/`scipy` dependencies.
2. **Exact Binomial Tail Sum & Kupiec / Christoffersen:** Hand-verified $LR_{uc}$, $x=0$, $x=N$, Markov transition counts $(n_{00}, n_{01}, n_{10}, n_{11})$, $LR_{ind}$, $LR_{cc}$, and undefined-cell fallbacks operate cleanly in isolated 64-digit Decimal contexts immune to caller traps (`prec=4, Inexact=True, ROUND_DOWN`).
3. **AST Purity & Strict Typing:** Zero `float` literals, zero banned imports (`random`, `numpy`, `scipy`, `pandas`, `sqlite3`), zero `datetime.now()` calls, and sorted `__all__` exports confirmed by `mypy --strict`, `ruff`, and `test_ast_purity_and_sorted_exports`.
4. **Module Coverage (Phase 10.9 suite):** 20/20 unit tests passed with **89% combined branch coverage** (`var_tests.py`: 95%, `es_tests.py`: 93%, `models.py`: 91%, `alignment.py`: 84%, `reporting.py`: 84%, `evaluation.py`: 83%, `_common.py`: 83%).

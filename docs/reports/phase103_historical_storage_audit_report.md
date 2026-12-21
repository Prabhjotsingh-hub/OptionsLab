# OptionsLab — Phase 10.3 Historical Storage, Ingestion & Offline Replay Audit Report

**Stage:** Phase 10.3  
**Baseline Commit:** `cbba28fd50475772e96c83c0895188e8bf4db50d` (`master` / `origin/main`)  
**Scope:** Historical storage (`sqlite_store.py`, `jsonl_store.py`, `storage.py`, `serialization.py`), NSE Bhavcopy parser (`bhavcopy.py`), provider abstractions & mock replay (`providers.py`), ingestion coordinator (`ingestion.py`), dataset snapshots (`snapshot.py`), Phase 10.3 enums/exceptions/bounds/exports, documentation, and unit tests.

---

## 1. Recovery & File-Integrity Investigation Summary

During Phase 10.3 remediation, five Phase 10.3 working-tree files (`market_data/historical/bhavcopy.py`, `jsonl_store.py`, `serialization.py`, `sqlite_store.py`, and `tests/unit/test_historical_storage_and_ingestion.py`) were repeatedly overwritten back to their pre-resumption (`10:18` baseline) byte sizes (`23982`, `34728`, `7704`, `60757`, and `25007` bytes) across four discrete windows (`10:26:00–10:26:05`, `10:28:12–10:28:20`, `10:32:59–10:33:07`, and `10:35:07–10:35:18` IST).

- **Ruled Out:** Git operations (all five files are untracked `??` in `git status`, `git reflog` showed no resets/checkouts, `git stash list` was empty, `.git/hooks` contained only `.sample` scripts), OneDrive (`C:\Users\Hp\OptionsLab` is outside `C:\Users\Hp\OneDrive`), and project `.vscode` config (absent). Inside the sandbox container (`Idle` + `powershell` only), host GUI processes are isolated.
- **Confirmed Evidence:** Each burst rewrote only those untracked Phase 10.3 files in strict alphabetical path order (`1–4s` spacing), including at `10:35:07–10:35:18` while no agent turn was active, and ceased completely after `10:35:18` once those editor buffers/tabs were no longer active (`34+` minutes of stability before recovery).
- **Recovery Checkpoint:** Pre-recovery backups of all five files were archived in session scratch, `git diff` confirmed `tests/unit/test_historical_data_domain.py` already retained Fix 4 (`sqlite3_allowed_files = {"sqlite_store.py"}`), and pre-/post-test SHA-256 hashes matched bit-for-bit across all subsequent verification runs (`362979...`, `D2173E...`, `591DBF...`, `2F9D98...`).

---

## 2. Independent Audit Findings & Remediations

### Critical / High Findings
- **None (0 Critical, 0 High).** Zero float arithmetic leaks into `core/` or `market_data/historical/`, zero SQL string interpolation of user inputs (parameterized queries only), zero fabricated Bhavcopy L1 bid/ask/IV values, and zero modifications to Phases 1–9.

### Medium & Low Findings Remediated
| ID | Severity | Location | Finding | Remediation Applied & Verified |
| :--- | :--- | :--- | :--- | :--- |
| **M-01** | Medium | `sqlite_store.py` | `_apply_migration_v1` used `conn.executescript(...)` inside `_transaction()` (`BEGIN IMMEDIATE`), causing Python's `sqlite3` to implicitly commit before DDL and fail with `OperationalError: cannot commit - no transaction is active`. | Replaced `executescript()` with a tuple of individually executed parameterized DDL statements inside `_transaction()` plus `conn.in_transaction` guards. |
| **M-02** | Medium | `serialization.py`, `jsonl_store.py`, `sqlite_store.py` | Writers serialized `model.model_dump(mode="json")` (preserving trailing zeroes like `"120.00"`) while `compute_canonical_content_sha256(model)` hashed normalized `Decimal` strings (`"120"`), causing `HistoricalIntegrityError` SHA-256 mismatches upon JSONL reload or SQLite `verify_integrity()`. | Added explicit `Enum` normalization and `serialize_canonical_payload(model)` in `serialization.py`; updated both stores to persist canonical payloads matching content SHA-256 digests cleanly. |
| **M-03** | Medium | `bhavcopy.py` | `quotes_out.append(quote)` ran before parsing optional `OPEN/HIGH/LOW/CLOSE` into `HistoricalPriceBar`, allowing a row with valid `SETTLE_PR` and malformed OHLC (`OPEN="BAD"`) to both emit a quote and enter `rejected_rows`. | Validated and constructed optional `bar_obj` (`validate_bounded_non_negative_decimal`) inside isolated Decimal validation *before* appending either `quote` or `bar_obj`. |
| **L-01** | Low | `sqlite_store.py` | Calling `current_schema_version_number()` on `SQLiteHistoricalStore(path, auto_migrate=False)` before `initialize_schema()` raised raw `sqlite3.OperationalError: no such table: schema_migrations`. | Checked `sqlite_master` for `schema_migrations` first and returned `0` cleanly when unmigrated. |
| **L-02** | Low | `test_historical_data_domain.py` | Pre-existing Phase 10.2 AST import scan banned `sqlite3` globally across `market_data/historical/*.py`. | Updated only the AST allowlist (`sqlite3_allowed_files = {"sqlite_store.py"}`), retaining strict `sqlite3` prohibition across every sibling historical module. |
| **L-03** | Low | `test_historical_storage_and_ingestion.py` | Audit 2 adversarial tests added covering intra-batch conflict/duplicate handling across SQLite & JSONL, tamper/supplementation/deletion detection in `verify_dataset_snapshot`, `auto_migrate=False`, future schema version rejection, full JSONL filter coverage, and multi-CSV ZIP / empty Bhavcopy error handling. | Added `TestAudit1AndAudit2StorageIngestionAdversarial`; post-remediation `pytest` (`29/29`) and `mypy --strict` / `ruff` pass with `>= 80%` branch coverage on every Phase 10.3 module (`82%` overall `market_data.historical`). |

---

## 3. Verification Scope & Architectural Guarantees Confirmed
- **Protected Boundaries Intact:** `core/`, Phases 1–9 tests, live broker adapters (`upstox*.py`, `angelone*.py`), and `pyproject.toml` dependencies remain untouched (`python 3.12.10` stdlib only).
- **Non-Fabrication & Causality:** Verified via Legacy (`NSE_FO_LEGACY_CSV`) and UDiFF (`NSE_FO_UDIFF_CSV`) Bhavcopy tests, point-in-time `clock_utc` (`available_at_utc <= clock_utc`) queries across both SQLite and JSONL, and immutable snapshot verification.

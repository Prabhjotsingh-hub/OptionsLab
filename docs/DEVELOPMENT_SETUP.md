# OptionsLab — Development Setup Guide

## 1. Prerequisites & Environment

- **Operating System**: Windows (PowerShell)
- **Python Version**: Python `3.12.10`
- **Virtual Environment**: Pre-configured at `C:\Users\Hp\OptionsLab\.venv`
- **Version Control**: Git repository at `C:\Users\Hp\OptionsLab\.git`

> **Important**: Always use the existing `.venv` virtual environment. Do not delete or recreate `.venv`, and do not install project dependencies globally.

---

## 2. Activating the Virtual Environment

From PowerShell in `C:\Users\Hp\OptionsLab`:

```powershell
.\.venv\Scripts\Activate.ps1
```

Alternatively, invoke binaries directly via `.\.venv\Scripts\python.exe`, `.\.venv\Scripts\ruff.exe`, and `.\.venv\Scripts\mypy.exe` without modifying your shell session.

Verify the active interpreter and package manager:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip --version
```

---

## 3. Dependency Installation

All Phase 1 runtime and quality dependencies are declared in [pyproject.toml](../pyproject.toml) and synchronized in [requirements.txt](../requirements.txt).

Install dependencies into `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 4. Environment Configuration

OptionsLab loads configuration from environment variables prefixed with `OPTIONSLAB_` and optionally from a local `.env` file.

1. Inspect `.env.example` for supported variables and safe defaults.
2. If local overrides are needed, copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Never commit `.env` or real credentials to Git (`.env` and `.env.*` are excluded via [.gitignore](../.gitignore)).

---

## 5. Running the Streamlit Application

Launch the minimal Phase 1 Streamlit health interface:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

If `.venv` is activated:

```powershell
python -m streamlit run app/main.py
```

---

## 6. Running Tests & Coverage

Run the entire unit and integration test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run tests with branch coverage analysis for `core`:

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=core --cov-report=term-missing
```

---

## 7. Static Analysis, Linting, and Formatting

### Linting (Ruff)
Check for linting, import sorting, and timezone-safety (`DTZ`) violations:

```powershell
.\.venv\Scripts\ruff.exe check .
```

### Formatting Check (Ruff Format)
Verify consistent formatting across all Python files:

```powershell
.\.venv\Scripts\ruff.exe format --check .
```

To automatically format modified files:

```powershell
.\.venv\Scripts\ruff.exe format .
```

### Static Type Checking (MyPy)
Run strict static type checking with the Pydantic v2 MyPy plugin:

```powershell
.\.venv\Scripts\mypy.exe .
```

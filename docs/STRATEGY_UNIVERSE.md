# OptionsLab Phase 12 — Strategy Universe & Capability Registry (`strategy/universe.py`)

**Version:** `STRATEGY_UNIVERSE_VERSION = "1.0.0"`  
**Entry Points:**
- `STRATEGY_CAPABILITY_REGISTRY: Mapping[StrategyFamily, StrategyArchetypeSpec]`
- `get_strategy_archetype(family: StrategyFamily) -> StrategyArchetypeSpec`
- `list_strategy_archetypes(*, include_conditional: bool = True, include_unsupported: bool = False) -> tuple[StrategyArchetypeSpec, ...]`
- `list_supported_strategy_families(*, include_conditional: bool = True) -> tuple[StrategyFamily, ...]`
- `check_strategy_family_eligibility(family: StrategyFamily, *, context: MarketContextSnapshot, generation_config: StrategyGenerationConfig) -> tuple[bool, StrategyRejectionRecord | None]`

---

## 1. Capability Truth Classification (All 17 `StrategyFamily` Members)

Every `StrategyFamily` is explicitly classified according to verified Phases 1–11 OptionLab engine capabilities:

| Support Level | Count | Families | Architectural & Risk Basis |
| :--- | :---: | :--- | :--- |
| `FULLY_SUPPORTED_SAME_EXPIRY` | 13 | `LONG_CALL`, `LONG_PUT`, `CASH_SECURED_PUT`, `BULL_CALL_SPREAD`, `BEAR_PUT_SPREAD`, `BULL_PUT_SPREAD`, `BEAR_CALL_SPREAD`, `LONG_STRADDLE`, `SHORT_STRADDLE`, `LONG_STRANGLE`, `SHORT_STRANGLE`, `IRON_CONDOR`, `IRON_BUTTERFLY` | All legs share a single European expiration $T$, supported natively by `core/strategy_payoff.py`, `core/pricing.py`, `core/greeks.py`, `core/risk.py`, and Phase 10 `compute_margin_requirement`. |
| `CONDITIONALLY_SUPPORTED_HORIZON_ONLY` | 2 | `CALENDAR_SPREAD`, `DIAGONAL_SPREAD` | Mixed expiries ($T_{\text{front}} < T_{\text{back}}$): `core/strategy_payoff.py` rejects mixed expirations, `ScenarioShockSpec` applies a uniform volatility shift across expirations, and `core/volatility.py` lacks continuous inter-expiry IV interpolation. Evaluated strictly over $MTM$ horizons $\le T_{\text{front}}$ without roll mechanics. |
| `UNSUPPORTED_REQUIRES_UNDERLYING_LEG` | 2 | `COVERED_CALL`, `PROTECTIVE_PUT` | `core/models/strategy.py` (`Strategy`) and `core/models/portfolio.py` (`Portfolio`) model option contracts only without underlying spot/futures legs. Explicitly blocked (`RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY`) and never approximated with synthetic Cash-Secured Put or Long Call substitutes. |

---

## 2. Archetype Contracts & Invariants (`StrategyArchetypeSpec`)

Each archetype defines:
1. **Leg Templates (`leg_templates: tuple[StrategyLegTemplate, ...]`):** Role names (unique per archetype), option types (`CALL`, `PUT`, or `None` when paired), directions (`LONG`/`SHORT`), quantity ratios, strike slots, and expiry slots (`requires_same_expiry=True` requires single `expiry_slot`; `requires_same_expiry=False` requires $\ge 2$ distinct slots).
2. **Payoff & Margin Classification (`PayoffRiskProfile`, `requires_margin_model`):**
   - `DEFINED_RISK_DEBIT` (`BULL_CALL_SPREAD`, `BEAR_PUT_SPREAD`, `CALENDAR_SPREAD`, `DIAGONAL_SPREAD`) — note reverse short-ITM/long-OTM diagonals collecting net credit retain strike-width risk and receive full uncapped short-option initial margin.
   - `DEFINED_RISK_CREDIT` (`BULL_PUT_SPREAD`, `BEAR_CALL_SPREAD`, `IRON_CONDOR`, `IRON_BUTTERFLY`).
   - `ASYMMETRIC_LONG_OPTIONALITY` (`LONG_CALL`, `LONG_PUT`, `LONG_STRADDLE`, `LONG_STRANGLE`, `PROTECTIVE_PUT`).
   - `CASH_SECURED_DOWNSIDE` (`CASH_SECURED_PUT`, `COVERED_CALL`).
   - `UNDEFINED_TWO_SIDED_TAIL_EXPOSED` (`SHORT_STRADDLE`, `SHORT_STRANGLE`) — blocked unless `StrategyGenerationConfig.allow_undefined_risk=True`.
   - `requires_margin_model=False` for pure long-option debit strategies; `requires_margin_model=True` for short/credit/CSP/calendar/diagonal/covered structures.
3. **Settlement, Asset Categories & Exercise Style:** All 17 option archetypes require `ExerciseStyle.EUROPEAN`, `requires_same_underlying=True`, explicit `SettlementType` (`CASH` or `PHYSICAL`), and support `AssetCategory.INDEX`, `AssetCategory.EQUITY`, and `AssetCategory.ETF` (`FX` / unsupported categories rejected cleanly).
4. **Structural Truth Enforcement (`_FAMILY_STRUCTURAL_TRUTH`):** Enforced automatically inside both `StrategyArchetypeSpec` and `StrategyCandidateSpec` validators so no caller can construct inconsistent archetype or candidate specs.

---

## 3. Family Eligibility Rules (`check_strategy_family_eligibility`)

`check_strategy_family_eligibility` validates runtime parameter types (`StrategyFamily`, `MarketContextSnapshot`, `StrategyGenerationConfig`) and applies deterministic rejection gates in priority order:

1. Ineligible or `BLOCKED_*` `MarketContextSnapshot` (`BLOCKED_STALE_DATA`, `BLOCKED_MISSING_CHAIN`, `BLOCKED_CAUSALITY`, `BLOCKED_SESSION_HALTED`) -> `INVALID_MARKET_CONTEXT`.
2. `UNSUPPORTED_REQUIRES_UNDERLYING_LEG` -> `UNSUPPORTED_STRATEGY_FAMILY`.
3. `family not in generation_config.allowed_families` -> `UNSUPPORTED_STRATEGY_FAMILY`.
4. `CONDITIONALLY_SUPPORTED_HORIZON_ONLY` while `allow_conditional_horizon_strategies=False` -> `UNSUPPORTED_STRATEGY_FAMILY`.
5. `UNDEFINED_UPSIDE` / `UNDEFINED_TWO_SIDED_TAIL_EXPOSED` while `allow_undefined_risk=False` -> `UNDEFINED_RISK_BLOCKED`.
6. Asset category incompatible (`context.underlying_asset.category not in spec.supported_asset_categories`) -> `UNSUPPORTED_STRATEGY_FAMILY`.
7. `spec.requires_volatility_summary=True` with missing `context.volatility_summary` -> `MISSING_CONTRACT_SPECIFICATION`.

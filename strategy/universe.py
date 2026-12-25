"""Strategy Universe & Capability Truth Registry (Component B, OptionsLab Phase 12.3)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from core.enums import AssetCategory, ExerciseStyle, OptionType, PositionDirection
from ml.regimes.enums import CanonicalRegimeLabel
from strategy.enums import (
    MarketContextStatus,
    PayoffRiskProfile,
    RejectionReasonCode,
    StrategyFamily,
    StrategySupportLevel,
)
from strategy.exceptions import StrategyValidationError
from strategy.models import (
    MarketContextSnapshot,
    StrategyArchetypeSpec,
    StrategyGenerationConfig,
    StrategyLegTemplate,
    StrategyRejectionRecord,
)

__all__ = [
    "STRATEGY_CAPABILITY_REGISTRY",
    "STRATEGY_UNIVERSE_VERSION",
    "check_strategy_family_eligibility",
    "get_strategy_archetype",
    "list_strategy_archetypes",
    "list_supported_strategy_families",
]

STRATEGY_UNIVERSE_VERSION: str = "1.0.0"

_STANDARD_OPTION_ASSET_CATEGORIES: tuple[AssetCategory, ...] = (
    AssetCategory.INDEX,
    AssetCategory.EQUITY,
    AssetCategory.ETF,
)

_ALL_OPTION_REGIMES: tuple[CanonicalRegimeLabel, ...] = (
    CanonicalRegimeLabel.LOW_VOLATILITY,
    CanonicalRegimeLabel.NORMAL_VOLATILITY,
    CanonicalRegimeLabel.ELEVATED_VOLATILITY,
    CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
)

_COMMON_SAME_EXPIRY_REJECTIONS: tuple[RejectionReasonCode, ...] = (
    RejectionReasonCode.STALE_MARKET_DATA,
    RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE,
    RejectionReasonCode.SPREAD_EXCEEDS_THRESHOLD,
    RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY,
    RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE,
    RejectionReasonCode.MISSING_SETTLEMENT_TYPE,
    RejectionReasonCode.PHYSICAL_EXPIRY_WEEK_BLOCKED,
    RejectionReasonCode.EXCEEDS_CAPITAL_OR_MARGIN,
)


def _build_capability_registry() -> Mapping[StrategyFamily, StrategyArchetypeSpec]:
    specs: dict[StrategyFamily, StrategyArchetypeSpec] = {
        StrategyFamily.LONG_CALL: StrategyArchetypeSpec(
            family=StrategyFamily.LONG_CALL,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            leg_templates=(
                StrategyLegTemplate(
                    role="long_call",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
            ),
            min_legs=1,
            max_legs=1,
            requires_same_expiry=True,
            requires_same_option_type=True,
            requires_margin_model=False,
            strike_relationship="Single positive CALL strike K > 0",
            expiry_relationship="Single valid European expiration T",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
            ),
            rejection_conditions=_COMMON_SAME_EXPIRY_REJECTIONS,
            limitations=(
                "Defined upfront debit loss (premium + entry fees); zero-dividend BSM pricing.",
            ),
        ),
        StrategyFamily.LONG_PUT: StrategyArchetypeSpec(
            family=StrategyFamily.LONG_PUT,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            leg_templates=(
                StrategyLegTemplate(
                    role="long_put",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
            ),
            min_legs=1,
            max_legs=1,
            requires_same_expiry=True,
            requires_same_option_type=True,
            requires_margin_model=False,
            strike_relationship="Single positive PUT strike K > 0",
            expiry_relationship="Single valid European expiration T",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=_COMMON_SAME_EXPIRY_REJECTIONS,
            limitations=(
                "Defined upfront debit loss (premium + entry fees); zero-dividend BSM pricing.",
            ),
        ),
        StrategyFamily.CASH_SECURED_PUT: StrategyArchetypeSpec(
            family=StrategyFamily.CASH_SECURED_PUT,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.CASH_SECURED_DOWNSIDE,
            leg_templates=(
                StrategyLegTemplate(
                    role="short_put",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
            ),
            min_legs=1,
            max_legs=1,
            requires_same_expiry=True,
            requires_same_option_type=True,
            strike_relationship="Single positive PUT strike K > 0 with full cash lock",
            expiry_relationship="Single valid European expiration T",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=_COMMON_SAME_EXPIRY_REJECTIONS,
            limitations=(
                "Requires full cash collateral >= K * qty * multiplier - net_entry_cash_flow; "
                "must never be sized as leveraged naked option margin.",
            ),
        ),
        StrategyFamily.BULL_CALL_SPREAD: StrategyArchetypeSpec(
            family=StrategyFamily.BULL_CALL_SPREAD,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.DEFINED_RISK_DEBIT,
            leg_templates=(
                StrategyLegTemplate(
                    role="long_call_low",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="short_call_high",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=True,
            requires_margin_model=False,
            strike_relationship="CALL strikes K_long < K_short with matched quantity",
            expiry_relationship="Identical expiration date T across both legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
            ),
            limitations=(
                "Defined risk upfront net debit; requires two-sided L1 liquidity across both legs.",
            ),
        ),
        StrategyFamily.BEAR_PUT_SPREAD: StrategyArchetypeSpec(
            family=StrategyFamily.BEAR_PUT_SPREAD,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.DEFINED_RISK_DEBIT,
            leg_templates=(
                StrategyLegTemplate(
                    role="short_put_low",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="long_put_high",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=True,
            requires_margin_model=False,
            strike_relationship="PUT strikes K_short < K_long with matched quantity",
            expiry_relationship="Identical expiration date T across both legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
            ),
            limitations=(
                "Defined risk upfront net debit; requires two-sided L1 liquidity across both legs.",
            ),
        ),
        StrategyFamily.BULL_PUT_SPREAD: StrategyArchetypeSpec(
            family=StrategyFamily.BULL_PUT_SPREAD,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.DEFINED_RISK_CREDIT,
            leg_templates=(
                StrategyLegTemplate(
                    role="long_put_low",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="short_put_high",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=True,
            strike_relationship="PUT strikes K_long < K_short with matched quantity",
            expiry_relationship="Identical expiration date T across both legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
            ),
            limitations=(
                "Defined credit spread; requires spread_groups margin cap <= width - credit.",
            ),
        ),
        StrategyFamily.BEAR_CALL_SPREAD: StrategyArchetypeSpec(
            family=StrategyFamily.BEAR_CALL_SPREAD,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.DEFINED_RISK_CREDIT,
            leg_templates=(
                StrategyLegTemplate(
                    role="short_call_low",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="long_call_high",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=True,
            strike_relationship="CALL strikes K_short < K_long with matched quantity",
            expiry_relationship="Identical expiration date T across both legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
            ),
            limitations=(
                "Defined credit spread; requires spread_groups margin cap <= width - credit.",
            ),
        ),
        StrategyFamily.LONG_STRADDLE: StrategyArchetypeSpec(
            family=StrategyFamily.LONG_STRADDLE,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            leg_templates=(
                StrategyLegTemplate(
                    role="long_call",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="long_put",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=False,
            requires_margin_model=False,
            strike_relationship="Matched strike K_call == K_put across CALL and PUT",
            expiry_relationship="Identical expiration date T across both legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(CanonicalRegimeLabel.LOW_VOLATILITY,),
            rejection_conditions=_COMMON_SAME_EXPIRY_REJECTIONS,
            limitations=(
                "Dual-leg entry slippage & spread drag; suffers theta decay if spot pins near K.",
            ),
        ),
        StrategyFamily.SHORT_STRADDLE: StrategyArchetypeSpec(
            family=StrategyFamily.SHORT_STRADDLE,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.UNDEFINED_TWO_SIDED_TAIL_EXPOSED,
            leg_templates=(
                StrategyLegTemplate(
                    role="short_call",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="short_put",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=False,
            strike_relationship="Matched strike K_call == K_put across short CALL and PUT",
            expiry_relationship="Identical expiration date T across both legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.UNDEFINED_RISK_BLOCKED,
            ),
            limitations=(
                "Unlimited call-side upside risk and severe put crash exposure; blocked unless "
                "allow_undefined_risk=True.",
            ),
        ),
        StrategyFamily.LONG_STRANGLE: StrategyArchetypeSpec(
            family=StrategyFamily.LONG_STRANGLE,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            leg_templates=(
                StrategyLegTemplate(
                    role="long_put_low",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="long_call_high",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=False,
            requires_margin_model=False,
            strike_relationship="PUT strike K_put < CALL strike K_call",
            expiry_relationship="Identical expiration date T across both legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(CanonicalRegimeLabel.LOW_VOLATILITY,),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
            ),
            limitations=("Defined upfront debit loss; wider break-even range than straddle.",),
        ),
        StrategyFamily.SHORT_STRANGLE: StrategyArchetypeSpec(
            family=StrategyFamily.SHORT_STRANGLE,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.UNDEFINED_TWO_SIDED_TAIL_EXPOSED,
            leg_templates=(
                StrategyLegTemplate(
                    role="short_put_low",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="short_call_high",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=False,
            strike_relationship="Short PUT strike K_put < short CALL strike K_call",
            expiry_relationship="Identical expiration date T across both legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
                RejectionReasonCode.UNDEFINED_RISK_BLOCKED,
            ),
            limitations=(
                "Unlimited call-side upside risk and severe put crash exposure; blocked unless "
                "allow_undefined_risk=True.",
            ),
        ),
        StrategyFamily.IRON_CONDOR: StrategyArchetypeSpec(
            family=StrategyFamily.IRON_CONDOR,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.DEFINED_RISK_CREDIT,
            leg_templates=(
                StrategyLegTemplate(
                    role="long_put_wing",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="short_put_body",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="short_call_body",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=2,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="long_call_wing",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=3,
                    expiry_slot=0,
                ),
            ),
            min_legs=4,
            max_legs=4,
            requires_same_expiry=True,
            requires_same_option_type=False,
            strike_relationship=(
                "Strictly ordered K_long_put < K_short_put < K_short_call < K_long_call"
            ),
            expiry_relationship="Identical expiration date T across all 4 legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
            ),
            limitations=(
                "4-leg spread incurrence across bid/ask; must supply ONE combined 4-leg "
                "spread_group in margin_registry to cap net risk at max wing width - credit.",
            ),
        ),
        StrategyFamily.IRON_BUTTERFLY: StrategyArchetypeSpec(
            family=StrategyFamily.IRON_BUTTERFLY,
            support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            risk_profile=PayoffRiskProfile.DEFINED_RISK_CREDIT,
            leg_templates=(
                StrategyLegTemplate(
                    role="long_put_wing",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="short_put_body",
                    option_type=OptionType.PUT,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="short_call_body",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="long_call_wing",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=2,
                    expiry_slot=0,
                ),
            ),
            min_legs=4,
            max_legs=4,
            requires_same_expiry=True,
            requires_same_option_type=False,
            strike_relationship=(
                "Strictly ordered K_long_put < K_body == K_short_put == K_short_call < K_long_call"
            ),
            expiry_relationship="Identical expiration date T across all 4 legs",
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
            ),
            limitations=(
                "4-leg pin-risk structure with elevated short ATM gamma; packaged as ONE 4-leg "
                "spread_group in margin_registry.",
            ),
        ),
        StrategyFamily.CALENDAR_SPREAD: StrategyArchetypeSpec(
            family=StrategyFamily.CALENDAR_SPREAD,
            support_level=StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY,
            risk_profile=PayoffRiskProfile.DEFINED_RISK_DEBIT,
            leg_templates=(
                StrategyLegTemplate(
                    role="short_front",
                    option_type=None,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="long_back",
                    option_type=None,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=1,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=False,
            requires_same_option_type=True,
            strike_relationship="Matched strike K1 == K2 with shared CALL or PUT option_type",
            expiry_relationship="Differing expiries T_front < T_back; horizon strictly <= T_front",
            required_volatility_fields=("bsm_implied_vol",),
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
            ),
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_EXPIRY_HORIZON,
                RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY,
            ),
            limitations=(
                "CONDITIONALLY_SUPPORTED_HORIZON_ONLY: core/strategy_payoff.py rejects mixed "
                "expiries; ScenarioShockSpec applies uniform vol shock across legs.",
                "core/volatility.py lacks continuous inter-expiry IV interpolation; evaluation "
                "restricted to MTM horizon <= T_front without roll mechanics.",
            ),
        ),
        StrategyFamily.DIAGONAL_SPREAD: StrategyArchetypeSpec(
            family=StrategyFamily.DIAGONAL_SPREAD,
            support_level=StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY,
            risk_profile=PayoffRiskProfile.DEFINED_RISK_DEBIT,
            leg_templates=(
                StrategyLegTemplate(
                    role="short_front",
                    option_type=None,
                    direction=PositionDirection.SHORT,
                    quantity_ratio=1,
                    strike_slot=0,
                    expiry_slot=0,
                ),
                StrategyLegTemplate(
                    role="long_back",
                    option_type=None,
                    direction=PositionDirection.LONG,
                    quantity_ratio=1,
                    strike_slot=1,
                    expiry_slot=1,
                ),
            ),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=False,
            requires_same_option_type=True,
            strike_relationship="Distinct strikes K1 != K2 with shared CALL or PUT option_type",
            expiry_relationship="Differing expiries T_front < T_back; horizon strictly <= T_front",
            required_volatility_fields=("bsm_implied_vol",),
            min_dte_days=2,
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=_ALL_OPTION_REGIMES,
            rejection_conditions=(
                *_COMMON_SAME_EXPIRY_REJECTIONS,
                RejectionReasonCode.INVALID_EXPIRY_HORIZON,
                RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
                RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY,
            ),
            limitations=(
                "CONDITIONALLY_SUPPORTED_HORIZON_ONLY: mixed-expiry, uniform ScenarioShockSpec, "
                "and inter-expiry IV interpolation limits as Calendar Spread; horizon <= T_front.",
                "Reverse short-ITM/long-OTM diagonals collecting net credit retain strike-width "
                "exposure and receive full uncapped short-option initial margin.",
            ),
        ),
        StrategyFamily.COVERED_CALL: StrategyArchetypeSpec(
            family=StrategyFamily.COVERED_CALL,
            support_level=StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG,
            risk_profile=PayoffRiskProfile.CASH_SECURED_DOWNSIDE,
            leg_templates=(),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=True,
            requires_underlying_leg=True,
            strike_relationship="Long Spot/Futures underlying + Short OTM CALL(K, T)",
            expiry_relationship="Unsupported: requires unmodeled underlying spot/futures leg",
            required_exercise_style=ExerciseStyle.EUROPEAN,
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=_ALL_OPTION_REGIMES,
            rejection_conditions=(RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY,),
            limitations=(
                "UNSUPPORTED_REQUIRES_UNDERLYING_LEG: core.models.strategy.Strategy and "
                "core.models.portfolio.Portfolio only hold OptionContract/OptionPosition items "
                "without spot/futures legs; never approximated via Cash-Secured Put.",
            ),
        ),
        StrategyFamily.PROTECTIVE_PUT: StrategyArchetypeSpec(
            family=StrategyFamily.PROTECTIVE_PUT,
            support_level=StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG,
            risk_profile=PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            leg_templates=(),
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_same_option_type=True,
            requires_underlying_leg=True,
            requires_margin_model=False,
            strike_relationship="Long Spot/Futures underlying + Long OTM/ATM PUT(K, T)",
            expiry_relationship="Unsupported: requires unmodeled underlying spot/futures leg",
            required_exercise_style=ExerciseStyle.EUROPEAN,
            supported_asset_categories=_STANDARD_OPTION_ASSET_CATEGORIES,
            compatible_regimes=_ALL_OPTION_REGIMES,
            rejection_conditions=(RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY,),
            limitations=(
                "UNSUPPORTED_REQUIRES_UNDERLYING_LEG: core.models.strategy.Strategy and "
                "core.models.portfolio.Portfolio lack spot equity/futures leg representation; "
                "never approximated via synthetic Long Call parity substitute.",
            ),
        ),
    }
    if set(specs) != set(StrategyFamily):
        missing = sorted(f.value for f in set(StrategyFamily) - set(specs))
        raise RuntimeError(f"STRATEGY_CAPABILITY_REGISTRY missing families: {missing}")
    return MappingProxyType(specs)


STRATEGY_CAPABILITY_REGISTRY: Mapping[StrategyFamily, StrategyArchetypeSpec] = (
    _build_capability_registry()
)


def get_strategy_archetype(family: StrategyFamily) -> StrategyArchetypeSpec:
    """Return the immutable capability truth specification for a StrategyFamily."""
    if not isinstance(family, StrategyFamily):
        raise StrategyValidationError(
            f"family must be a StrategyFamily enum member; got {type(family).__name__}."
        )
    return STRATEGY_CAPABILITY_REGISTRY[family]


def list_strategy_archetypes(
    *,
    include_conditional: bool = True,
    include_unsupported: bool = False,
) -> tuple[StrategyArchetypeSpec, ...]:
    """List strategy archetypes filtered deterministically by verified support level."""
    if not isinstance(include_conditional, bool):
        raise StrategyValidationError(
            f"include_conditional must be a bool; got {type(include_conditional).__name__}."
        )
    if not isinstance(include_unsupported, bool):
        raise StrategyValidationError(
            f"include_unsupported must be a bool; got {type(include_unsupported).__name__}."
        )
    out: list[StrategyArchetypeSpec] = []
    for fam in StrategyFamily:
        spec = STRATEGY_CAPABILITY_REGISTRY[fam]
        if spec.support_level == StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG and (
            not include_unsupported
        ):
            continue
        if (
            spec.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY
            and not include_conditional
        ):
            continue
        out.append(spec)
    return tuple(out)


def list_supported_strategy_families(
    *,
    include_conditional: bool = True,
) -> tuple[StrategyFamily, ...]:
    """Return tuple of all StrategyFamily values supported at Stage 12.3+."""
    if not isinstance(include_conditional, bool):
        raise StrategyValidationError(
            f"include_conditional must be a bool; got {type(include_conditional).__name__}."
        )
    return tuple(
        spec.family
        for spec in list_strategy_archetypes(
            include_conditional=include_conditional,
            include_unsupported=False,
        )
    )


def check_strategy_family_eligibility(
    family: StrategyFamily,
    *,
    context: MarketContextSnapshot,
    generation_config: StrategyGenerationConfig,
) -> tuple[bool, StrategyRejectionRecord | None]:
    """Evaluate policy, structural support, and asset compatibility for a StrategyFamily."""
    if not isinstance(context, MarketContextSnapshot):
        raise StrategyValidationError("context must be MarketContextSnapshot.")
    if not isinstance(generation_config, StrategyGenerationConfig):
        raise StrategyValidationError("generation_config must be StrategyGenerationConfig.")

    spec = get_strategy_archetype(family)
    if not context.eligibility.is_eligible_for_recommendation_generation or (
        context.context_status
        in (
            MarketContextStatus.BLOCKED_STALE_DATA,
            MarketContextStatus.BLOCKED_MISSING_CHAIN,
            MarketContextStatus.BLOCKED_CAUSALITY,
            MarketContextStatus.BLOCKED_SESSION_HALTED,
        )
    ):
        return False, StrategyRejectionRecord(
            candidate_id=f"family_{family.value}",
            family=family,
            reason_code=RejectionReasonCode.INVALID_MARKET_CONTEXT,
            detail=(
                f"MarketContext '{context.context_id}' is ineligible "
                f"(status={context.context_status.value})."
            ),
            observed_value=context.context_status.value,
            threshold_value="ELIGIBLE_CONTEXT",
        )

    if spec.support_level == StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG:
        return False, StrategyRejectionRecord(
            candidate_id=f"family_{family.value}",
            family=family,
            reason_code=RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY,
            detail=spec.limitations[0] if spec.limitations else "Strategy family is unsupported.",
            observed_value=spec.support_level.value,
            threshold_value="SUPPORTED_OPTION_ONLY",
        )

    if family not in generation_config.allowed_families:
        return False, StrategyRejectionRecord(
            candidate_id=f"family_{family.value}",
            family=family,
            reason_code=RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY,
            detail=f"{family.value} is excluded by generation_config.allowed_families.",
            observed_value=family.value,
            threshold_value=",".join(f.value for f in generation_config.allowed_families),
        )

    if (
        spec.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY
        and not generation_config.allow_conditional_horizon_strategies
    ):
        return False, StrategyRejectionRecord(
            candidate_id=f"family_{family.value}",
            family=family,
            reason_code=RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY,
            detail=(
                f"{family.value} is CONDITIONALLY_SUPPORTED_HORIZON_ONLY and disabled by "
                "generation_config.allow_conditional_horizon_strategies=False."
            ),
            observed_value=spec.support_level.value,
            threshold_value="allow_conditional_horizon_strategies=True",
        )

    if (
        spec.risk_profile
        in (
            PayoffRiskProfile.UNDEFINED_UPSIDE,
            PayoffRiskProfile.UNDEFINED_TWO_SIDED_TAIL_EXPOSED,
        )
        and not generation_config.allow_undefined_risk
    ):
        return False, StrategyRejectionRecord(
            candidate_id=f"family_{family.value}",
            family=family,
            reason_code=RejectionReasonCode.UNDEFINED_RISK_BLOCKED,
            detail=(
                f"{family.value} carries {spec.risk_profile.value}; blocked while "
                "allow_undefined_risk=False."
            ),
            observed_value=spec.risk_profile.value,
            threshold_value="DEFINED_RISK_ONLY",
        )

    if context.underlying_asset.category not in spec.supported_asset_categories:
        return False, StrategyRejectionRecord(
            candidate_id=f"family_{family.value}",
            family=family,
            reason_code=RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY,
            detail=(
                f"Asset category '{context.underlying_asset.category.value}' unsupported for "
                f"{family.value}."
            ),
            observed_value=context.underlying_asset.category.value,
            threshold_value=",".join(c.value for c in spec.supported_asset_categories),
        )

    if spec.requires_volatility_summary and context.volatility_summary is None:
        return False, StrategyRejectionRecord(
            candidate_id=f"family_{family.value}",
            family=family,
            reason_code=RejectionReasonCode.MISSING_CONTRACT_SPECIFICATION,
            detail=f"{family.value} requires VolatilitySurfaceSummary in MarketContextSnapshot.",
        )

    return True, None

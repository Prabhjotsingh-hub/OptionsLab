"""Pure-Decimal Portfolio Risk Attribution Engine (Phase 9.5).

Implements mathematically exact, permutation-invariant risk decomposition across empirical
(Historical Simulation & Monte Carlo) and parametric (Delta-Normal) portfolio loss models:
- Tie-group-averaged Euler Component ES & VaR for `EMPIRICAL_LOWER` and `LINEAR_TYPE_7`.
- Analytical Euler Component VaR/ES for Parametric Delta-Normal (`Cov(L_i, L_p) / sigma_p`).
- Leave-one-out Incremental VaR & ES on identical scenario paths / covariance geometry.
- Standalone component VaR/ES, undiversified sums, diversification benefit & ratio,
  allocation residuals, and risk-share HHI bounded cleanly in `[0, 1]`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Clamped,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    FloatOperation,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)

from core.enums import EmpiricalQuantileMethod, PortfolioComponentKind
from core.exceptions import (
    PortfolioConsistencyError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
    RiskCalculationError,
    RiskValidationError,
)
from core.models.portfolio import (
    MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS,
    PortfolioRiskContribution,
    _exposure_math_tolerance,
)
from core.models.portfolio_risk import (
    MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS,
    PartitionAllocationResidual,
    PortfolioAttributionConfig,
)
from core.models.risk import MAX_HISTORICAL_LOSS_OBSERVATIONS, EmpiricalVarEsResult
from core.risk import _compute_empirical_var_es_core
from core.validators import CALCULATION_DECIMAL_PRECISION, coerce_strict_decimal

_PUBLIC_PRECISION: int = CALCULATION_DECIMAL_PRECISION
_EXACT_WORK_PRECISION: int = 80
_COMPARE_PRECISION: int = 2_050
_ZERO = Decimal("0")
_ONE = Decimal("1")
_HALF = Decimal("0.5")

_WORKING_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: True,
    DivisionByZero: True,
    Overflow: True,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}


@contextmanager
def _isolated_ctx(
    prec: int = _EXACT_WORK_PRECISION,
    *,
    operation: str = "Portfolio attribution calculation",
) -> Iterator[Context]:
    ctx = Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        with localcontext(ctx) as active_ctx:
            yield active_ctx
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            f"{operation} encountered numerical domain error: {exc}"
        ) from exc


def _round_public_28(value: Decimal) -> Decimal:
    ctx = Context(
        prec=_PUBLIC_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        rounded = ctx.plus(value)
    except (Overflow, InvalidOperation) as exc:
        raise RiskCalculationError(
            "Attributed portfolio risk value overflows supported 28-digit Decimal range."
        ) from exc
    if not rounded.is_finite():
        raise RiskCalculationError("Attributed portfolio risk value is not finite.")
    return _ZERO if rounded == _ZERO else rounded


def _normalize_zero(value: Decimal) -> Decimal:
    return _ZERO if value == _ZERO else value


def _compute_empirical_scenario_weights(
    *,
    losses: Sequence[Decimal],
    alpha: Decimal,
    method: EmpiricalQuantileMethod,
    work_prec: int,
) -> tuple[EmpiricalVarEsResult, list[Decimal], list[Decimal]]:
    """Return `(var_es_result, scenario_var_w, scenario_es_w)` tie-averaged in O(N log N)."""
    n = len(losses)
    if n == 0:
        raise RiskValidationError("Scenario losses cannot be empty.")

    summary = _compute_empirical_var_es_core(
        cleaned_losses=list(losses),
        alpha=alpha,
        method=method,
    )

    with _isolated_ctx(
        max(work_prec, _EXACT_WORK_PRECISION), operation="Empirical weight construction"
    ) as ctx:
        indexed = sorted(
            ((losses[idx], idx) for idx in range(n)), key=lambda pair: (pair[0], pair[1])
        )
        raw_var_w = [_ZERO] * n
        raw_es_w = [_ZERO] * n

        if method == EmpiricalQuantileMethod.EMPIRICAL_LOWER:
            n_dec = Decimal(n)
            alpha_n = ctx.multiply(alpha, n_dec)
            k_star = int(alpha_n.to_integral_value(rounding=ROUND_CEILING))
            if k_star < 1:
                k_star = 1
            elif k_star > n:
                k_star = n

            tail_w = ctx.multiply(ctx.subtract(_ONE, alpha), n_dec)
            raw_var_w[k_star - 1] = _ONE
            raw_es_w[k_star - 1] = ctx.divide(ctx.subtract(Decimal(k_star), alpha_n), tail_w)
            inv_tail_w = ctx.divide(_ONE, tail_w)
            for pos_idx in range(k_star, n):
                raw_es_w[pos_idx] = inv_tail_w
        else:
            if n == 1:
                raw_var_w[0] = _ONE
                raw_es_w[0] = _ONE
            else:
                n_minus_1 = Decimal(n - 1)
                one_minus_alpha = ctx.subtract(_ONE, alpha)
                pos = ctx.multiply(alpha, n_minus_1)
                m_idx = int(pos.to_integral_value(rounding=ROUND_FLOOR))
                if m_idx >= n - 1:
                    m_idx = n - 2
                    g = _ONE
                else:
                    g = ctx.subtract(pos, Decimal(m_idx))

                one_minus_g = ctx.subtract(_ONE, g)
                raw_var_w[m_idx] = one_minus_g
                raw_var_w[m_idx + 1] = g

                # Exact linear-knot trapezoid ES weights over order statistics L_(m)..L_(N-1)
                denom_2 = ctx.multiply(Decimal("2"), ctx.multiply(n_minus_1, one_minus_alpha))
                raw_es_w[m_idx] = ctx.add(
                    raw_es_w[m_idx],
                    ctx.divide(ctx.multiply(one_minus_g, one_minus_g), denom_2),
                )
                raw_es_w[m_idx + 1] = ctx.add(
                    raw_es_w[m_idx + 1],
                    ctx.divide(ctx.multiply(one_minus_g, ctx.add(_ONE, g)), denom_2),
                )
                seg_w = ctx.divide(_ONE, denom_2)
                for seg_idx in range(m_idx + 1, n - 1):
                    raw_es_w[seg_idx] = ctx.add(raw_es_w[seg_idx], seg_w)
                    raw_es_w[seg_idx + 1] = ctx.add(raw_es_w[seg_idx + 1], seg_w)

        scen_var_weights = [_ZERO] * n
        scen_es_weights = [_ZERO] * n

        # Average weights across every tied total-loss value group for permutation invariance
        grp_start = 0
        while grp_start < n:
            val_ref = indexed[grp_start][0]
            grp_end = grp_start + 1
            while grp_end < n and indexed[grp_end][0] == val_ref:
                grp_end += 1

            grp_len = grp_end - grp_start
            if grp_len == 1:
                orig_idx = indexed[grp_start][1]
                scen_var_weights[orig_idx] = raw_var_w[grp_start]
                scen_es_weights[orig_idx] = raw_es_w[grp_start]
            else:
                grp_len_dec = Decimal(grp_len)
                sum_v = _ZERO
                sum_e = _ZERO
                for pos_idx in range(grp_start, grp_end):
                    sum_v = ctx.add(sum_v, raw_var_w[pos_idx])
                    sum_e = ctx.add(sum_e, raw_es_w[pos_idx])
                avg_v = ctx.divide(sum_v, grp_len_dec)
                avg_e = ctx.divide(sum_e, grp_len_dec)
                for pos_idx in range(grp_start, grp_end):
                    orig_idx = indexed[pos_idx][1]
                    scen_var_weights[orig_idx] = avg_v
                    scen_es_weights[orig_idx] = avg_e

            grp_start = grp_end

    return summary, scen_var_weights, scen_es_weights


def _compute_hhi(
    component_es_values: Sequence[Decimal],
    *,
    work_prec: int,
) -> Decimal:
    """Compute bounded Herfindahl concentration index in [0, 1] from component ES magnitudes."""
    if not component_es_values:
        return _ZERO
    with _isolated_ctx(max(work_prec, _EXACT_WORK_PRECISION), operation="HHI calculation") as ctx:
        mags = [val.copy_abs() for val in component_es_values]
        total_mag = _ZERO
        for m in mags:
            total_mag = ctx.add(total_mag, m)
        if total_mag == _ZERO:
            return _ZERO
        hhi_w = _ZERO
        for m in mags:
            share = ctx.divide(m, total_mag)
            hhi_w = ctx.add(hhi_w, ctx.multiply(share, share))
        hhi_pub = _round_public_28(hhi_w)
        if hhi_pub > _ONE and hhi_pub - _ONE <= Decimal("1e-26"):
            hhi_pub = _ONE
    return hhi_pub


def _select_primary_kind(
    *,
    available_kinds: Sequence[PortfolioComponentKind],
    has_nonzero_foreign_cash_fx: bool,
) -> PortfolioComponentKind:
    """Select the canonical exhaustive top-level partition for diversification & residuals."""
    avail_set = set(available_kinds)
    if has_nonzero_foreign_cash_fx:
        if PortfolioComponentKind.CURRENCY in avail_set:
            return PortfolioComponentKind.CURRENCY
        if PortfolioComponentKind.ASSET in avail_set:
            return PortfolioComponentKind.ASSET
    elif PortfolioComponentKind.ASSET in avail_set:
        return PortfolioComponentKind.ASSET
    elif PortfolioComponentKind.CURRENCY in avail_set:
        return PortfolioComponentKind.CURRENCY

    if PortfolioComponentKind.STRATEGY in avail_set or PortfolioComponentKind.POSITION in avail_set:
        return (
            PortfolioComponentKind.STRATEGY
            if PortfolioComponentKind.STRATEGY in avail_set
            else PortfolioComponentKind.POSITION
        )
    return available_kinds[0]


def _build_empirical_attribution_outputs(
    *,
    portfolio_losses_work: Sequence[Decimal],
    component_records: Sequence[
        tuple[PortfolioComponentKind, str, str, Decimal, Sequence[Decimal], bool]
    ],
    exhaustive_kinds: frozenset[PortfolioComponentKind],
    has_nonzero_foreign_cash_fx: bool,
    base_currency: str,
    alpha: Decimal,
    quantile_method: EmpiricalQuantileMethod,
    attribution_config: PortfolioAttributionConfig,
    work_prec: int,
) -> tuple[
    EmpiricalVarEsResult,
    tuple[PortfolioRiskContribution, ...],
    tuple[PartitionAllocationResidual, ...],
    PortfolioComponentKind,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    bool,
]:
    """Compute portfolio VaR/ES + per-component attribution across requested granularities."""
    total_count = len(component_records)
    if total_count > MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS:
        raise PortfolioResourceLimitError(
            f"Attribution contribution count ({total_count}) exceeds maximum "
            f"({MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS})."
        )
    if total_count > MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS:
        raise PortfolioResourceLimitError(
            f"Attribution component count ({total_count}) exceeds safety limit "
            f"({MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS})."
        )

    n = len(portfolio_losses_work)
    work_p = max(work_prec, _EXACT_WORK_PRECISION)
    port_res, var_weights, es_weights = _compute_empirical_scenario_weights(
        losses=portfolio_losses_work,
        alpha=alpha,
        method=quantile_method,
        work_prec=work_p,
    )
    port_var = port_res.var_loss
    port_es = port_res.expected_shortfall_loss

    if not component_records or not (
        attribution_config.include_standalone_risk
        or attribution_config.include_component_attribution
        or attribution_config.include_incremental_risk
    ):
        primary_kind = attribution_config.granularities[0]
        return (
            port_res,
            (),
            (),
            primary_kind,
            None if not attribution_config.include_standalone_risk else _ZERO,
            None if not attribution_config.include_standalone_risk else _ZERO,
            None if not attribution_config.include_standalone_risk else _ZERO,
            None if not attribution_config.include_standalone_risk else _ZERO,
            None,
            None if not attribution_config.include_component_attribution else _ZERO,
            None if not attribution_config.include_component_attribution else _ZERO,
            None if not attribution_config.include_component_attribution else _ZERO,
            False,
        )

    contributions: list[PortfolioRiskContribution] = []
    by_kind_records: dict[
        PortfolioComponentKind,
        list[tuple[PortfolioRiskContribution, Decimal | None, Decimal | None]],
    ] = {}

    for kind, comp_id, _comp_ccy, unit_w, comp_losses, _is_exh in component_records:
        if len(comp_losses) != n:
            raise PortfolioConsistencyError(
                f"Component ({kind.value}, '{comp_id}') loss vector length ({len(comp_losses)}) "
                f"does not match portfolio scenario count ({n})."
            )
        st_var: Decimal | None = None
        st_es: Decimal | None = None
        if attribution_config.include_standalone_risk:
            st_res = _compute_empirical_var_es_core(
                cleaned_losses=list(comp_losses),
                alpha=alpha,
                method=quantile_method,
            )
            st_var = st_res.var_loss
            st_es = st_res.expected_shortfall_loss

        comp_var: Decimal | None = None
        comp_es: Decimal | None = None
        marg_var: Decimal | None = None
        marg_es: Decimal | None = None
        pct_var: Decimal | None = None
        pct_es: Decimal | None = None
        div_es: Decimal | None = None
        cvar_w: Decimal | None = None
        ces_w: Decimal | None = None

        if attribution_config.include_component_attribution:
            with _isolated_ctx(work_p, operation=f"Component attribution '{comp_id}'") as ctx:
                cv_acc = _ZERO
                ce_acc = _ZERO
                for idx in range(n):
                    loss_i = comp_losses[idx]
                    cv_acc = ctx.add(cv_acc, ctx.multiply(var_weights[idx], loss_i))
                    ce_acc = ctx.add(ce_acc, ctx.multiply(es_weights[idx], loss_i))
                cvar_w = cv_acc
                ces_w = ce_acc
                comp_var = _round_public_28(cvar_w)
                comp_es = _round_public_28(ces_w)

                if attribution_config.include_marginal_risk:
                    if unit_w <= _ZERO:
                        raise RiskCalculationError(
                            f"Component ({kind.value}, '{comp_id}') marginal unit weight must be "
                            f"positive; got {unit_w}."
                        )
                    marg_var = _round_public_28(ctx.divide(cvar_w, unit_w))
                    marg_es = _round_public_28(ctx.divide(ces_w, unit_w))

                if port_var != _ZERO:
                    pct_var = _round_public_28(ctx.divide(comp_var, port_var))
                if port_es != _ZERO:
                    pct_es = _round_public_28(ctx.divide(comp_es, port_es))
                if st_es is not None:
                    div_es = _round_public_28(ctx.subtract(st_es, comp_es))

        inc_var: Decimal | None = None
        inc_es: Decimal | None = None
        if attribution_config.include_incremental_risk:
            with _isolated_ctx(work_p, operation=f"Leave-one-out incremental '{comp_id}'") as ctx:
                loo_losses = [
                    ctx.subtract(portfolio_losses_work[idx], comp_losses[idx]) for idx in range(n)
                ]
            loo_res = _compute_empirical_var_es_core(
                cleaned_losses=loo_losses,
                alpha=alpha,
                method=quantile_method,
            )
            with _isolated_ctx(work_p, operation=f"Incremental diff '{comp_id}'") as ctx:
                inc_var = _round_public_28(ctx.subtract(port_var, loo_res.var_loss))
                inc_es = _round_public_28(ctx.subtract(port_es, loo_res.expected_shortfall_loss))

        item = PortfolioRiskContribution(
            component_kind=kind,
            component_id=comp_id,
            currency=base_currency,
            standalone_var=st_var,
            standalone_es=st_es,
            marginal_var=marg_var,
            marginal_es=marg_es,
            component_var=comp_var,
            component_es=comp_es,
            incremental_var=inc_var,
            incremental_es=inc_es,
            pct_of_portfolio_var=pct_var,
            pct_of_portfolio_es=pct_es,
            diversification_benefit_es=div_es,
        )
        contributions.append(item)
        by_kind_records.setdefault(kind, []).append((item, cvar_w, ces_w))

    # Partition residual diagnostics
    residuals: list[PartitionAllocationResidual] = []
    holding_kinds = {PortfolioComponentKind.STRATEGY, PortfolioComponentKind.POSITION}
    seen_holding_partition = False
    for kind in attribution_config.granularities:
        if kind in holding_kinds:
            if seen_holding_partition:
                continue
            seen_holding_partition = True
            group_entries = [
                rec
                for hk in (PortfolioComponentKind.STRATEGY, PortfolioComponentKind.POSITION)
                for rec in by_kind_records.get(hk, ())
            ]
            diag_kind = kind
            is_exh = (
                PortfolioComponentKind.STRATEGY in exhaustive_kinds
                or PortfolioComponentKind.POSITION in exhaustive_kinds
            )
        else:
            group_entries = by_kind_records.get(kind, [])
            diag_kind = kind
            is_exh = kind in exhaustive_kinds

        if not group_entries:
            residuals.append(
                PartitionAllocationResidual(
                    component_kind=diag_kind,
                    component_count=0,
                    component_es_sum=_ZERO
                    if attribution_config.include_component_attribution
                    else None,
                    es_residual=port_es.copy_abs()
                    if attribution_config.include_component_attribution
                    else None,
                    component_var_sum=_ZERO
                    if attribution_config.include_component_attribution
                    else None,
                    var_residual=port_var.copy_abs()
                    if attribution_config.include_component_attribution
                    else None,
                    is_exhaustive_partition=is_exh,
                )
            )
            continue

        ces_sum_out: Decimal | None = None
        es_res_out: Decimal | None = None
        cvar_sum_out: Decimal | None = None
        var_res_out: Decimal | None = None
        if attribution_config.include_component_attribution:
            with _isolated_ctx(work_p, operation="Partition allocation residual") as ctx:
                sum_cv = _ZERO
                sum_ce = _ZERO
                for _c_item, cv_w, ce_w in group_entries:
                    assert cv_w is not None and ce_w is not None
                    sum_cv = ctx.add(sum_cv, cv_w)
                    sum_ce = ctx.add(sum_ce, ce_w)
                cvar_sum_out = _round_public_28(sum_cv)
                ces_sum_out = _round_public_28(sum_ce)
                var_res_out = _round_public_28(ctx.subtract(port_var, cvar_sum_out).copy_abs())
                es_res_out = _round_public_28(ctx.subtract(port_es, ces_sum_out).copy_abs())

        residuals.append(
            PartitionAllocationResidual(
                component_kind=diag_kind,
                component_count=len(group_entries),
                component_es_sum=ces_sum_out,
                es_residual=es_res_out,
                component_var_sum=cvar_sum_out,
                var_residual=var_res_out,
                is_exhaustive_partition=is_exh,
            )
        )

    primary_kind = _select_primary_kind(
        available_kinds=list(by_kind_records.keys()),
        has_nonzero_foreign_cash_fx=has_nonzero_foreign_cash_fx,
    )
    if primary_kind in holding_kinds:
        primary_entries = [
            rec
            for hk in (PortfolioComponentKind.STRATEGY, PortfolioComponentKind.POSITION)
            for rec in by_kind_records.get(hk, ())
        ]
    else:
        primary_entries = by_kind_records.get(primary_kind, [])

    undiv_var: Decimal | None = None
    undiv_es: Decimal | None = None
    div_ben_var: Decimal | None = None
    div_ben_es: Decimal | None = None
    div_ratio: Decimal | None = None

    if attribution_config.include_standalone_risk:
        with _isolated_ctx(work_p, operation="Diversification summary calculation") as ctx:
            u_v = _ZERO
            u_e = _ZERO
            for c_item, _, _ in primary_entries:
                assert c_item.standalone_var is not None and c_item.standalone_es is not None
                u_v = ctx.add(u_v, c_item.standalone_var)
                u_e = ctx.add(u_e, c_item.standalone_es)
            undiv_var = _round_public_28(u_v)
            undiv_es = _round_public_28(u_e)
            div_ben_var = _round_public_28(ctx.subtract(undiv_var, port_var))
            div_ben_es = _round_public_28(ctx.subtract(undiv_es, port_es))
            if undiv_var > _ZERO:
                div_ratio = _round_public_28(ctx.divide(port_var, undiv_var))
            elif undiv_es > _ZERO:
                div_ratio = _round_public_28(ctx.divide(port_es, undiv_es))
            else:
                div_ratio = None

    es_residual_primary: Decimal | None = None
    var_residual_primary: Decimal | None = None
    hhi_val: Decimal | None = None
    non_exact_var_alloc = False

    if attribution_config.include_component_attribution:
        prim_diag = next(
            (r for r in residuals if r.component_kind == primary_kind),
            residuals[0],
        )
        es_residual_primary = prim_diag.es_residual
        var_residual_primary = prim_diag.var_residual
        primary_ces_items = [
            c_item.component_es
            for c_item, _, _ in primary_entries
            if c_item.component_es is not None
        ]
        hhi_val = _compute_hhi(primary_ces_items, work_prec=work_p)

        if var_residual_primary is not None and primary_entries:
            var_tol = _exposure_math_tolerance(
                port_var,
                *(
                    c_item.component_var
                    for c_item, _, _ in primary_entries
                    if c_item.component_var is not None
                ),
                reported_output=var_residual_primary,
            )
            if var_residual_primary > var_tol:
                non_exact_var_alloc = True

    return (
        port_res,
        tuple(contributions),
        tuple(residuals),
        primary_kind,
        undiv_var,
        undiv_es,
        div_ben_var,
        div_ben_es,
        div_ratio,
        es_residual_primary,
        var_residual_primary,
        hhi_val,
        non_exact_var_alloc,
    )


def _compute_parametric_attribution_outputs(
    *,
    port_var: Decimal,
    port_es: Decimal,
    port_sigma: Decimal,
    h_eff: Decimal,
    h_cal: Decimal,
    covariance_matrix: tuple[tuple[Decimal, ...], ...],
    mean_vector: tuple[Decimal, ...],
    total_sensitivities: list[Decimal],
    total_theta_base: Decimal,
    z_alpha: Decimal,
    es_mult: Decimal,
    component_specs: Sequence[
        tuple[PortfolioComponentKind, str, str, Decimal, list[Decimal], Decimal, bool, int | None]
    ],
    exhaustive_kinds: frozenset[PortfolioComponentKind],
    has_nonzero_foreign_cash_fx: bool,
    base_currency: str,
    attribution_config: PortfolioAttributionConfig,
    work_prec: int,
) -> tuple[
    tuple[PortfolioRiskContribution, ...],
    tuple[PartitionAllocationResidual, ...],
    PortfolioComponentKind,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
]:
    """Compute exact analytical Euler Component VaR/ES, Standalone, and Incremental VaR/ES."""
    k_dim = len(total_sensitivities)
    total_count = len(component_specs)
    if total_count > MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS:
        raise PortfolioResourceLimitError(
            f"Attribution contribution count ({total_count}) exceeds maximum "
            f"({MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS})."
        )
    if total_count > MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS:
        raise PortfolioResourceLimitError(
            f"Attribution component count ({total_count}) exceeds safety limit "
            f"({MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS})."
        )

    if not component_specs or not (
        attribution_config.include_standalone_risk
        or attribution_config.include_component_attribution
        or attribution_config.include_incremental_risk
    ):
        primary_kind = attribution_config.granularities[0]
        return (
            (),
            (),
            primary_kind,
            None if not attribution_config.include_standalone_risk else _ZERO,
            None if not attribution_config.include_standalone_risk else _ZERO,
            None if not attribution_config.include_standalone_risk else _ZERO,
            None if not attribution_config.include_standalone_risk else _ZERO,
            None,
            None if not attribution_config.include_component_attribution else _ZERO,
            None if not attribution_config.include_component_attribution else _ZERO,
            None if not attribution_config.include_component_attribution else _ZERO,
        )

    work_p = max(work_prec, _EXACT_WORK_PRECISION)

    with _isolated_ctx(work_p, operation="Parametric covariance-vector product") as ctx:
        # Sigma * g (per-unit covariance before h_eff scaling)
        sigma_g: list[Decimal] = [_ZERO] * k_dim
        for row_idx in range(k_dim):
            acc = _ZERO
            row = covariance_matrix[row_idx]
            for col_idx in range(k_dim):
                g_c = total_sensitivities[col_idx]
                if g_c != _ZERO and row[col_idx] != _ZERO:
                    acc = ctx.add(acc, ctx.multiply(row[col_idx], g_c))
            sigma_g[row_idx] = acc

        # Compute portfolio total expected factor drift once via total_sensitivities
        port_mu_factor = _ZERO
        for idx in range(k_dim):
            if total_sensitivities[idx] != _ZERO and mean_vector[idx] != _ZERO:
                port_mu_factor = ctx.add(
                    port_mu_factor, ctx.multiply(total_sensitivities[idx], mean_vector[idx])
                )

    def _quad_form(vec: list[Decimal]) -> Decimal:
        with _isolated_ctx(work_p, operation="Quadratic variance evaluation") as ctx:
            q_val = _ZERO
            for r_i in range(k_dim):
                v_r = vec[r_i]
                if v_r == _ZERO:
                    continue
                row = covariance_matrix[r_i]
                row_dot = _ZERO
                for c_i in range(k_dim):
                    v_c = vec[c_i]
                    if v_c != _ZERO and row[c_i] != _ZERO:
                        row_dot = ctx.add(row_dot, ctx.multiply(row[c_i], v_c))
                q_val = ctx.add(q_val, ctx.multiply(v_r, row_dot))
            if q_val < _ZERO:
                if q_val.copy_abs() <= Decimal("1e-35"):
                    q_val = _ZERO
                else:
                    raise RiskCalculationError(
                        f"Covariance quadratic form became strictly negative ({q_val}); "
                        "matrix not PSD."
                    )
            return ctx.sqrt(ctx.multiply(h_eff, q_val))

    contributions: list[PortfolioRiskContribution] = []
    by_kind_records: dict[
        PortfolioComponentKind,
        list[tuple[PortfolioRiskContribution, Decimal | None, Decimal | None]],
    ] = {}

    for kind, comp_id, _comp_ccy, unit_w, g_vec, theta_b, _is_exh, rf_idx in component_specs:
        with _isolated_ctx(work_p, operation=f"Parametric component '{comp_id}'") as ctx:
            mu_comp = _ZERO
            cov_comp_tot = _ZERO
            for k_idx in range(k_dim):
                gk = g_vec[k_idx]
                if gk != _ZERO:
                    if mean_vector[k_idx] != _ZERO:
                        mu_comp = ctx.add(mu_comp, ctx.multiply(gk, mean_vector[k_idx]))
                    if sigma_g[k_idx] != _ZERO:
                        cov_comp_tot = ctx.add(cov_comp_tot, ctx.multiply(gk, sigma_g[k_idx]))

            expected_loss_comp = ctx.minus(
                ctx.add(ctx.multiply(theta_b, h_cal), ctx.multiply(h_eff, mu_comp))
            )

        st_var: Decimal | None = None
        st_es: Decimal | None = None
        if attribution_config.include_standalone_risk:
            sigma_comp = _quad_form(g_vec)
            with _isolated_ctx(work_p, operation=f"Parametric standalone '{comp_id}'") as ctx:
                st_var = _round_public_28(
                    ctx.add(expected_loss_comp, ctx.multiply(z_alpha, sigma_comp))
                )
                st_es = _round_public_28(
                    ctx.add(expected_loss_comp, ctx.multiply(es_mult, sigma_comp))
                )

        comp_var: Decimal | None = None
        comp_es: Decimal | None = None
        marg_var: Decimal | None = None
        marg_es: Decimal | None = None
        pct_var: Decimal | None = None
        pct_es: Decimal | None = None
        div_es: Decimal | None = None
        cvar_w: Decimal | None = None
        ces_w: Decimal | None = None

        if attribution_config.include_component_attribution:
            with _isolated_ctx(work_p, operation=f"Parametric Euler component '{comp_id}'") as ctx:
                beta_cov = (
                    _ZERO
                    if port_sigma == _ZERO
                    else ctx.divide(ctx.multiply(h_eff, cov_comp_tot), port_sigma)
                )
                cvar_w = ctx.add(expected_loss_comp, ctx.multiply(z_alpha, beta_cov))
                ces_w = ctx.add(expected_loss_comp, ctx.multiply(es_mult, beta_cov))
                comp_var = _round_public_28(cvar_w)
                comp_es = _round_public_28(ces_w)

                if attribution_config.include_marginal_risk:
                    if unit_w <= _ZERO:
                        raise RiskCalculationError(
                            f"Component ({kind.value}, '{comp_id}') marginal weight must be > 0."
                        )
                    if kind == PortfolioComponentKind.RISK_FACTOR and rf_idx is not None:
                        # Analytical sensitivity derivative dRisk/dg_k (valid even when g_k == 0)
                        rf_mu = ctx.minus(ctx.multiply(h_eff, mean_vector[rf_idx]))
                        rf_cov = (
                            _ZERO
                            if port_sigma == _ZERO
                            else ctx.divide(ctx.multiply(h_eff, sigma_g[rf_idx]), port_sigma)
                        )
                        marg_var = _round_public_28(ctx.add(rf_mu, ctx.multiply(z_alpha, rf_cov)))
                        marg_es = _round_public_28(ctx.add(rf_mu, ctx.multiply(es_mult, rf_cov)))
                    else:
                        marg_var = _round_public_28(ctx.divide(cvar_w, unit_w))
                        marg_es = _round_public_28(ctx.divide(ces_w, unit_w))

                if port_var != _ZERO:
                    pct_var = _round_public_28(ctx.divide(comp_var, port_var))
                if port_es != _ZERO:
                    pct_es = _round_public_28(ctx.divide(comp_es, port_es))
                if st_es is not None:
                    div_es = _round_public_28(ctx.subtract(st_es, comp_es))

        inc_var: Decimal | None = None
        inc_es: Decimal | None = None
        if attribution_config.include_incremental_risk:
            with _isolated_ctx(work_p, operation=f"Parametric LOO vector '{comp_id}'") as ctx:
                g_loo = [ctx.subtract(total_sensitivities[i], g_vec[i]) for i in range(k_dim)]
                theta_loo = ctx.subtract(total_theta_base, theta_b)
                mu_f_loo = ctx.subtract(port_mu_factor, mu_comp)
                expected_loss_loo = ctx.minus(
                    ctx.add(ctx.multiply(theta_loo, h_cal), ctx.multiply(h_eff, mu_f_loo))
                )
            sigma_loo = _quad_form(g_loo)
            with _isolated_ctx(work_p, operation=f"Parametric LOO diff '{comp_id}'") as ctx:
                loo_var = _round_public_28(
                    ctx.add(expected_loss_loo, ctx.multiply(z_alpha, sigma_loo))
                )
                loo_es = _round_public_28(
                    ctx.add(expected_loss_loo, ctx.multiply(es_mult, sigma_loo))
                )
                inc_var = _round_public_28(ctx.subtract(port_var, loo_var))
                inc_es = _round_public_28(ctx.subtract(port_es, loo_es))

        item = PortfolioRiskContribution(
            component_kind=kind,
            component_id=comp_id,
            currency=base_currency,
            standalone_var=st_var,
            standalone_es=st_es,
            marginal_var=marg_var,
            marginal_es=marg_es,
            component_var=comp_var,
            component_es=comp_es,
            incremental_var=inc_var,
            incremental_es=inc_es,
            pct_of_portfolio_var=pct_var,
            pct_of_portfolio_es=pct_es,
            diversification_benefit_es=div_es,
        )
        contributions.append(item)
        by_kind_records.setdefault(kind, []).append((item, cvar_w, ces_w))

    residuals: list[PartitionAllocationResidual] = []
    holding_kinds = {PortfolioComponentKind.STRATEGY, PortfolioComponentKind.POSITION}
    seen_holding_partition = False
    for kind in attribution_config.granularities:
        if kind in holding_kinds:
            if seen_holding_partition:
                continue
            seen_holding_partition = True
            group_entries = [
                rec
                for hk in (PortfolioComponentKind.STRATEGY, PortfolioComponentKind.POSITION)
                for rec in by_kind_records.get(hk, ())
            ]
            diag_kind = kind
            is_exh = (
                PortfolioComponentKind.STRATEGY in exhaustive_kinds
                or PortfolioComponentKind.POSITION in exhaustive_kinds
            )
        else:
            group_entries = by_kind_records.get(kind, [])
            diag_kind = kind
            is_exh = kind in exhaustive_kinds

        ces_sum_out: Decimal | None = None
        es_res_out: Decimal | None = None
        cvar_sum_out: Decimal | None = None
        var_res_out: Decimal | None = None
        if attribution_config.include_component_attribution:
            with _isolated_ctx(work_p, operation="Parametric partition residual") as ctx:
                sum_cv = _ZERO
                sum_ce = _ZERO
                for _c_item, cv_w, ce_w in group_entries:
                    assert cv_w is not None and ce_w is not None
                    sum_cv = ctx.add(sum_cv, cv_w)
                    sum_ce = ctx.add(sum_ce, ce_w)
                cvar_sum_out = _round_public_28(sum_cv)
                ces_sum_out = _round_public_28(sum_ce)
                var_res_out = _round_public_28(ctx.subtract(port_var, cvar_sum_out).copy_abs())
                es_res_out = _round_public_28(ctx.subtract(port_es, ces_sum_out).copy_abs())

        residuals.append(
            PartitionAllocationResidual(
                component_kind=diag_kind,
                component_count=len(group_entries),
                component_es_sum=ces_sum_out,
                es_residual=es_res_out,
                component_var_sum=cvar_sum_out,
                var_residual=var_res_out,
                is_exhaustive_partition=is_exh,
            )
        )

    primary_kind = _select_primary_kind(
        available_kinds=list(by_kind_records.keys()),
        has_nonzero_foreign_cash_fx=has_nonzero_foreign_cash_fx,
    )
    if primary_kind in holding_kinds:
        primary_entries = [
            rec
            for hk in (PortfolioComponentKind.STRATEGY, PortfolioComponentKind.POSITION)
            for rec in by_kind_records.get(hk, ())
        ]
    else:
        primary_entries = by_kind_records.get(primary_kind, [])

    undiv_var: Decimal | None = None
    undiv_es: Decimal | None = None
    div_ben_var: Decimal | None = None
    div_ben_es: Decimal | None = None
    div_ratio: Decimal | None = None

    if attribution_config.include_standalone_risk:
        with _isolated_ctx(work_p, operation="Parametric diversification summary") as ctx:
            u_v = _ZERO
            u_e = _ZERO
            for c_item, _, _ in primary_entries:
                assert c_item.standalone_var is not None and c_item.standalone_es is not None
                u_v = ctx.add(u_v, c_item.standalone_var)
                u_e = ctx.add(u_e, c_item.standalone_es)
            undiv_var = _round_public_28(u_v)
            undiv_es = _round_public_28(u_e)
            div_ben_var = _round_public_28(ctx.subtract(undiv_var, port_var))
            div_ben_es = _round_public_28(ctx.subtract(undiv_es, port_es))
            if undiv_var > _ZERO:
                div_ratio = _round_public_28(ctx.divide(port_var, undiv_var))
            elif undiv_es > _ZERO:
                div_ratio = _round_public_28(ctx.divide(port_es, undiv_es))
            else:
                div_ratio = None

    es_residual_primary: Decimal | None = None
    var_residual_primary: Decimal | None = None
    hhi_val: Decimal | None = None
    if attribution_config.include_component_attribution:
        prim_diag = next(
            (r for r in residuals if r.component_kind == primary_kind),
            residuals[0],
        )
        es_residual_primary = prim_diag.es_residual
        var_residual_primary = prim_diag.var_residual
        primary_ces_items = [
            c_item.component_es
            for c_item, _, _ in primary_entries
            if c_item.component_es is not None
        ]
        hhi_val = _compute_hhi(primary_ces_items, work_prec=work_p)

    return (
        tuple(contributions),
        tuple(residuals),
        primary_kind,
        undiv_var,
        undiv_es,
        div_ben_var,
        div_ben_es,
        div_ratio,
        es_residual_primary,
        var_residual_primary,
        hhi_val,
    )


def attribute_portfolio_scenario_losses(
    *,
    portfolio_id: str,
    base_currency: str,
    confidence_level: Decimal | int | str,
    component_losses: Mapping[tuple[PortfolioComponentKind, str], Sequence[Decimal | int | str]],
    component_unit_weights: Mapping[tuple[PortfolioComponentKind, str], Decimal | int | str]
    | None = None,
    primary_kind: PortfolioComponentKind = PortfolioComponentKind.ASSET,
    quantile_method: EmpiricalQuantileMethod = EmpiricalQuantileMethod.EMPIRICAL_LOWER,
    include_standalone_risk: bool = True,
    include_component_attribution: bool = True,
    include_incremental_risk: bool = True,
    include_marginal_risk: bool = True,
) -> tuple[
    EmpiricalVarEsResult,
    tuple[PortfolioRiskContribution, ...],
    tuple[PartitionAllocationResidual, ...],
    Decimal,
    Decimal,
]:
    """Attribute an explicit multi-component scenario loss table with tie-group Euler ES.

    Useful as a standalone quantitative attribution entry point and test oracle over discrete
    scenario loss matrices. Returns `(portfolio_var_es, contributions, residuals,
    es_allocation_residual, var_allocation_residual)`.
    """
    if not portfolio_id or not isinstance(portfolio_id, str) or not portfolio_id.strip():
        raise PortfolioValidationError("portfolio_id must be a non-blank string.")
    if not isinstance(base_currency, str) or len(base_currency.strip()) != 3:
        raise PortfolioValidationError("base_currency must be a 3-letter ISO currency code.")
    alpha = coerce_strict_decimal(confidence_level, "confidence_level")
    if alpha <= _ZERO or alpha >= _ONE:
        raise RiskValidationError("confidence_level must satisfy 0 < confidence_level < 1.")
    if not isinstance(component_losses, Mapping) or len(component_losses) == 0:
        raise PortfolioValidationError("component_losses must be a non-empty mapping.")
    if len(component_losses) > MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS:
        raise PortfolioResourceLimitError(
            f"component_losses count ({len(component_losses)}) exceeds "
            f"{MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS}."
        )

    cleaned_comp_losses: dict[tuple[PortfolioComponentKind, str], list[Decimal]] = {}
    n_scenarios: int | None = None
    kinds_present: list[PortfolioComponentKind] = []
    for key, seq in component_losses.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise PortfolioValidationError(
                "component_losses keys must be (PortfolioComponentKind, component_id) tuples."
            )
        kind, comp_id = key
        if (
            not isinstance(kind, PortfolioComponentKind)
            or not isinstance(comp_id, str)
            or not comp_id.strip()
        ):
            raise PortfolioValidationError(f"Invalid component key {key!r}.")
        if kind not in kinds_present:
            kinds_present.append(kind)
        if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence):
            raise PortfolioValidationError(f"Scenario sequence for {key!r} must be a sequence.")
        vals = [
            _normalize_zero(coerce_strict_decimal(v, f"component_losses[{comp_id}][{i}]"))
            for i, v in enumerate(seq)
        ]
        if len(vals) == 0:
            raise PortfolioValidationError(f"Scenario sequence for {key!r} cannot be empty.")
        if len(vals) > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise PortfolioResourceLimitError(
                f"Scenario count ({len(vals)}) exceeds {MAX_HISTORICAL_LOSS_OBSERVATIONS}."
            )
        if n_scenarios is None:
            n_scenarios = len(vals)
        elif len(vals) != n_scenarios:
            raise PortfolioConsistencyError(
                f"Component {key!r} scenario count ({len(vals)}) != {n_scenarios}."
            )
        cleaned_comp_losses[(kind, comp_id.strip())] = vals

    with _isolated_ctx(_EXACT_WORK_PRECISION, operation="Standalone scenario attribution"):
        if primary_kind not in kinds_present:
            raise PortfolioConsistencyError(
                f"primary_kind '{primary_kind.value}' has no entries in component_losses."
            )
        assert n_scenarios is not None

        port_losses = [_ZERO] * n_scenarios
        for (kind, _cid), seq in cleaned_comp_losses.items():
            if kind == primary_kind:
                for idx in range(n_scenarios):
                    port_losses[idx] = port_losses[idx] + seq[idx]

        unit_w_map: dict[tuple[PortfolioComponentKind, str], Decimal] = {}
        for key in cleaned_comp_losses:
            if component_unit_weights is not None and key in component_unit_weights:
                w = coerce_strict_decimal(component_unit_weights[key], f"weight[{key[1]}]")
                if w <= _ZERO:
                    raise RiskValidationError(
                        "component_unit_weights entries must be strictly positive."
                    )
                unit_w_map[key] = w
            else:
                unit_w_map[key] = _ONE

        attr_cfg = PortfolioAttributionConfig(
            granularities=tuple(kinds_present),
            include_standalone_risk=include_standalone_risk,
            include_component_attribution=include_component_attribution,
            include_incremental_risk=include_incremental_risk,
            include_marginal_risk=include_marginal_risk and include_component_attribution,
        )
        records = [
            (
                kind,
                cid,
                base_currency.strip().upper(),
                unit_w_map[(kind, cid)],
                seq,
                kind == primary_kind,
            )
            for (kind, cid), seq in cleaned_comp_losses.items()
        ]
        (
            port_res,
            contribs,
            residuals,
            _sel_kind,
            _uv,
            _ue,
            _dbv,
            _dbe,
            _dr,
            es_res_p,
            var_res_p,
            _hhi,
            _non_exact_v,
        ) = _build_empirical_attribution_outputs(
            portfolio_losses_work=port_losses,
            component_records=records,
            exhaustive_kinds=frozenset({primary_kind}),
            has_nonzero_foreign_cash_fx=(primary_kind == PortfolioComponentKind.CURRENCY),
            base_currency=base_currency.strip().upper(),
            alpha=alpha,
            quantile_method=quantile_method,
            attribution_config=attr_cfg,
            work_prec=_EXACT_WORK_PRECISION,
        )
        return (
            port_res,
            contribs,
            residuals,
            es_res_p if es_res_p is not None else _ZERO,
            var_res_p if var_res_p is not None else _ZERO,
        )


__all__ = [
    "attribute_portfolio_scenario_losses",
]

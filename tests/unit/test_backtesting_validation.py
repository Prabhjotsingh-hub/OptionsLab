"""Comprehensive unit, oracle, purging/embargo, leakage, DSR & holdout tests for Phase 10.8."""

from __future__ import annotations

import ast
import json
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import (
    Decimal,
    FloatOperation,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

import backtesting
import backtesting.validation as bt_val
from backtesting import (
    MAX_VALIDATION_OBSERVATIONS,
    BenchmarkObservation,
    BootstrapMethod,
    CausalDataView,
    EmbargoConfig,
    EmbargoMode,
    ExclusionReason,
    ExecutionQuoteBasis,
    ExecutionReport,
    FeeChargeBasis,
    FoldBoundary,
    FoldConstructionError,
    FoldPartitionRole,
    FourLedgerAccountant,
    HoldoutContaminationError,
    HoldoutLifecycleState,
    HoldoutRegistry,
    InformationInterval,
    LeakageDetectionError,
    LeakageType,
    LiquiditySourceKind,
    MetricAvailabilityStatus,
    MultipleTestingDependenceMode,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    OverlapBoundaryMode,
    ParameterCandidateSpec,
    PreprocessingFitRecord,
    PurgedFold,
    PurgingEmbargoError,
    SelectionContaminationError,
    SelectionCriterionConfig,
    SelectionTieBreakPolicy,
    SimulationClock,
    TemporalObservation,
    TimeInForce,
    TransactionCostBreakdown,
    ValidationError,
    ValidationPersistenceError,
    ValidationResourceLimitError,
    ValidationStatisticalError,
    ValidationWarningCode,
    WalkForwardConfig,
    WalkForwardMode,
    apply_purging_and_embargo,
    audit_causal_view_boundary,
    compute_benjamini_hochberg_fdr,
    compute_block_bootstrap_ci,
    compute_deflated_sharpe_ratio,
    create_holdout_specification,
    detect_validation_leakage,
    deterministic_u01_sequence,
    generate_performance_report,
    generate_walk_forward_folds,
    generate_walk_forward_validation_report,
    intervals_overlap,
    inverse_standard_normal_cdf,
    isolated_validation_decimal_context,
    load_holdout_receipt_json,
    load_validation_report_json,
    pure_decimal_sqrt,
    run_controlled_parameter_selection,
    run_nested_walk_forward_selection,
    save_holdout_receipt_json,
    save_validation_report_json,
    serialize_validation_report_json,
)
from backtesting.execution.models import (
    FillPricingBreakdown,
    FillRecord,
    OrderStateSnapshot,
)
from core.enums import ExerciseStyle, OptionType, SettlementType
from core.pricing import standard_normal_cdf
from market_data.historical import (
    ExpiryCadence,
    HistoricalInstrumentVersion,
    HistoricalOptionContract,
    SQLiteHistoricalStore,
)
from market_data.instruments import InstrumentKind, InstrumentStatus

_ROOT = Path(__file__).resolve().parents[2]


def _utc(year: int, month: int, day: int, hour: int = 4, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _obs(
    sid: str,
    t_obs: datetime,
    *,
    hold_hours: int = 24,
    info_start: datetime | None = None,
    info_end: datetime | None = None,
    leg_intervals: tuple[InformationInterval, ...] = (),
    periodic_return: Decimal | str | None = None,
) -> TemporalObservation:
    exit_ts = t_obs + timedelta(hours=hold_hours)
    lbl_ts = exit_ts
    i_start = info_start if info_start is not None else t_obs
    i_end = info_end if info_end is not None else lbl_ts
    return TemporalObservation(
        sample_id=sid,
        observation_timestamp_utc=t_obs,
        signal_timestamp_utc=t_obs,
        decision_timestamp_utc=t_obs,
        entry_timestamp_utc=t_obs,
        exit_timestamp_utc=exit_ts,
        label_available_at_utc=lbl_ts,
        information_interval=InformationInterval(
            start_utc=i_start, end_utc=i_end, interval_label=f"iv_{sid}"
        ),
        leg_intervals=leg_intervals,
        periodic_return=Decimal(periodic_return) if periodic_return is not None else None,
    )


class TestValidationPurityAndModels:
    """AST purity, sorted exports, timezone normalization, dirty Decimal isolation & caps."""

    def test_ast_purity_zero_floats_zero_random_and_sorted_exports(self) -> None:
        val_dir = _ROOT / "backtesting" / "validation"
        py_files = sorted(val_dir.glob("*.py"))
        assert len(py_files) == 12
        forbidden = {
            "sqlite3",
            "numpy",
            "scipy",
            "pandas",
            "random",
            "httpx",
            "websockets",
            "sqlalchemy",
            "psycopg",
            "streamlit",
            "requests",
            "urllib3",
            "aiohttp",
        }
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    raise AssertionError(f"Binary float literal in {path.name}: {node.value}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden, f"Forbidden import {top} in {path.name}"
                if isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {top} in {path.name}"
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "now"
                ):
                    raise AssertionError(f"Wall-clock datetime.now() in {path.name}")

        assert bt_val.__all__ == sorted(
            bt_val.__all__, key=lambda s: (0 if s.isupper() else 1 if s[0].isupper() else 2, s)
        )
        assert backtesting.__all__ == sorted(
            backtesting.__all__,
            key=lambda s: (0 if s.isupper() else 1 if s[0].isupper() else 2, s),
        )
        for sym in bt_val.__all__:
            assert hasattr(bt_val, sym)
            assert hasattr(backtesting, sym)

    def test_timezone_normalization_temporal_validators_and_dirty_decimal_context(self) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        ist_dt = datetime(2025, 3, 1, 9, 30, tzinfo=ist)
        obs = _obs("s_ist", ist_dt, hold_hours=6)
        assert obs.observation_timestamp_utc == _utc(2025, 3, 1, 4, 0)
        assert obs.exit_timestamp_utc == _utc(2025, 3, 1, 10, 0)

        # Reject naive timestamp
        with pytest.raises(PydanticValidationError):
            _obs("s_naive", _utc(2025, 3, 1, 9, 30).replace(tzinfo=None))

        # Reject info interval ending before outcome exit
        with pytest.raises(PydanticValidationError):
            TemporalObservation(
                sample_id="s_short_iv",
                observation_timestamp_utc=_utc(2025, 3, 1, 4, 0),
                signal_timestamp_utc=_utc(2025, 3, 1, 4, 0),
                decision_timestamp_utc=_utc(2025, 3, 1, 4, 0),
                exit_timestamp_utc=_utc(2025, 3, 3, 4, 0),
                label_available_at_utc=_utc(2025, 3, 3, 4, 0),
                information_interval=InformationInterval(
                    start_utc=_utc(2025, 3, 1, 4, 0),
                    end_utc=_utc(2025, 3, 1, 5, 0),  # truncated at signal!
                ),
            )

        # Reject multi-leg interval exceeding outer envelope
        with pytest.raises(PydanticValidationError):
            _obs(
                "s_bad_leg",
                _utc(2025, 3, 1, 4, 0),
                hold_hours=24,
                leg_intervals=(
                    InformationInterval(
                        start_utc=_utc(2025, 3, 1, 4, 0),
                        end_utc=_utc(2025, 3, 5, 4, 0),
                        interval_label="far_leg",
                    ),
                ),
            )

        # Dirty caller Decimal context isolation across DSR, FDR, bootstrap & PRNG
        with localcontext() as ctx:
            ctx.prec = 4
            ctx.traps[Inexact] = True
            ctx.traps[FloatOperation] = True
            u = deterministic_u01_sequence(seed=7, count=8)
            dsr = compute_deflated_sharpe_ratio(
                observed_periodic_sharpe=Decimal("0.25"),
                sample_size=100,
                num_trials=10,
                trial_sharpe_variance=Decimal("0.01"),
            )
            fdr = compute_benjamini_hochberg_fdr(
                p_values=[("h1", Decimal("0.01")), ("h2", Decimal("0.04"))]
            )
            assert getcontext().prec == 4
            assert len(u) == 8
            assert dsr.deflated_sharpe_probability.status == MetricAvailabilityStatus.COMPUTED
            assert fdr.rejected_count == 2

        # Duplicate sample_id & bounds check
        with pytest.raises(PurgingEmbargoError):
            apply_purging_and_embargo(
                boundary=FoldBoundary(
                    fold_index=0,
                    fold_id="f0",
                    mode=WalkForwardMode.ROLLING,
                    train_start_utc=_utc(2025, 1, 1),
                    train_end_utc=_utc(2025, 1, 10),
                    test_start_utc=_utc(2025, 1, 10),
                    test_end_utc=_utc(2025, 1, 15),
                ),
                observations=[_obs("dup", _utc(2025, 1, 2)), _obs("dup", _utc(2025, 1, 3))],
            )
        with pytest.raises(ValidationResourceLimitError):
            generate_walk_forward_folds(
                observations=[
                    _obs(f"x{i}", _utc(2025, 1, 1) + timedelta(minutes=i), hold_hours=1)
                    for i in range(10)
                ]
                * 0
                + [_obs("a", _utc(2025, 1, 1))] * (MAX_VALIDATION_OBSERVATIONS + 1),
                config=WalkForwardConfig(
                    validation_id="cap",
                    train_window_seconds=86_400,
                    test_window_seconds=86_400,
                    step_seconds=86_400,
                ),
            )


class TestWalkForwardFolds:
    """Rolling/expanding deterministic folds, irregular timestamps, empty folds & holdout guard."""

    def test_rolling_and_expanding_hand_oracles_and_input_permutation_determinism(self) -> None:
        base = _utc(2025, 1, 1, 4, 0)
        # 13 daily observations (days 0..12) so F3 [6,10)->[10,12) fits inside dataset horizon
        obs = [_obs(f"d{i:02d}", base + timedelta(days=i), hold_hours=12) for i in range(13)]
        day = 86_400

        # Rolling: train=4d, test=2d, step=2d -> folds:
        # F0: [0,4) -> [4,6), F1: [2,6) -> [6,8), F2: [4,8) -> [8,10), F3: [6,10) -> [10,12)
        roll_cfg = WalkForwardConfig(
            validation_id="roll_oracle",
            mode=WalkForwardMode.ROLLING,
            train_window_seconds=4 * day,
            test_window_seconds=2 * day,
            step_seconds=2 * day,
            holdout_start_utc=base + timedelta(days=12),
        )
        roll_sched = generate_walk_forward_folds(observations=obs, config=roll_cfg)
        assert roll_sched.holdout_quarantined_sample_ids == ("d12",)
        assert len(roll_sched.folds) == 4
        assert roll_sched.folds[0].train_sample_ids == ("d00", "d01", "d02", "d03")
        assert roll_sched.folds[0].test_sample_ids == ("d04", "d05")
        assert roll_sched.folds[3].train_sample_ids == ("d06", "d07", "d08", "d09")
        assert roll_sched.folds[3].test_sample_ids == ("d10", "d11")

        # Reversed input produces identical schedule SHA-256!
        roll_rev = generate_walk_forward_folds(observations=list(reversed(obs)), config=roll_cfg)
        assert roll_rev.schedule_sha256 == roll_sched.schedule_sha256

        # Expanding: init=4d, test=2d, step=2d + holdout_start_utc at day 10
        # Quarantines d10, d11; allows F0 [0,4)->[4,6), F1 [0,6)->[6,8), F2 [0,8)->[8,10)
        exp_cfg = WalkForwardConfig(
            validation_id="exp_oracle",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=4 * day,
            test_window_seconds=2 * day,
            step_seconds=2 * day,
            holdout_start_utc=base + timedelta(days=10),
        )
        exp_sched = generate_walk_forward_folds(observations=obs, config=exp_cfg)
        assert exp_sched.holdout_quarantined_sample_ids == ("d10", "d11", "d12")
        assert len(exp_sched.folds) == 3
        assert exp_sched.folds[2].train_sample_ids == (
            "d00",
            "d01",
            "d02",
            "d03",
            "d04",
            "d05",
            "d06",
            "d07",
        )
        assert exp_sched.folds[2].test_sample_ids == ("d08", "d09")

    def test_empty_folds_insufficient_observations_and_irregular_timestamps(self) -> None:
        base = _utc(2025, 2, 1, 4, 0)
        day = 86_400
        # Missing observations in days 5..6 creates an empty test window when min_test=1
        sparse_obs = [
            _obs("s0", base, hold_hours=6),
            _obs("s1", base + timedelta(days=1), hold_hours=6),
            _obs("s2", base + timedelta(days=2), hold_hours=6),
            _obs("s4", base + timedelta(days=4, hours=3), hold_hours=6),
            _obs("s7", base + timedelta(days=7, hours=7), hold_hours=6),
            _obs("s8", base + timedelta(days=8, hours=1), hold_hours=6),
        ]
        strict_cfg = WalkForwardConfig(
            validation_id="strict_empty",
            mode=WalkForwardMode.ROLLING,
            train_window_seconds=3 * day,
            test_window_seconds=2 * day,
            step_seconds=2 * day,
            allow_empty_folds=False,
        )
        with pytest.raises(FoldConstructionError):
            generate_walk_forward_folds(observations=sparse_obs, config=strict_cfg)

        lenient_cfg = strict_cfg.model_copy(update={"allow_empty_folds": True})
        sched = generate_walk_forward_folds(observations=sparse_obs, config=lenient_cfg)
        assert sched.skipped_fold_count >= 1
        assert ValidationWarningCode.EMPTY_FOLD_SKIPPED in sched.warnings


class TestPurgingAndEmbargo:
    """Overlapping trades, adjacent boundaries, multi-leg strategies & embargo exactness."""

    def test_overlapping_trades_adjacent_boundary_and_multileg_purging(self) -> None:
        # Fold: Train [Jan 1, Jan 10), Test [Jan 10, Jan 15)
        boundary = FoldBoundary(
            fold_index=0,
            fold_id="purge_oracle",
            mode=WalkForwardMode.ROLLING,
            train_start_utc=_utc(2025, 1, 1),
            train_end_utc=_utc(2025, 1, 10),
            test_start_utc=_utc(2025, 1, 10),
            test_end_utc=_utc(2025, 1, 15),
        )
        # 1. clean_early: Jan 2..Jan 4 (strictly before test -> RETAINED always)
        s_clean = _obs("clean_early", _utc(2025, 1, 2), hold_hours=48)
        # 2. exact_touch: Jan 8..Jan 10 (end == test_start: INCLUSIVE purges, HALF_OPEN retains!)
        s_touch = _obs("exact_touch", _utc(2025, 1, 8), hold_hours=48)
        # 3. single_overlap: Jan 9..Jan 12 (overlaps test -> PURGED always!)
        s_ov = _obs("single_overlap", _utc(2025, 1, 9), hold_hours=72)
        # 4. multileg_overlap: Jan 5..Jan 11 via long leg 2 (near leg Jan 5..6, far leg Jan 5..11)
        s_multi = _obs(
            "multileg_overlap",
            _utc(2025, 1, 5),
            hold_hours=24,
            info_end=_utc(2025, 1, 11),
            leg_intervals=(
                InformationInterval(
                    start_utc=_utc(2025, 1, 5), end_utc=_utc(2025, 1, 6), interval_label="short"
                ),
                InformationInterval(
                    start_utc=_utc(2025, 1, 5), end_utc=_utc(2025, 1, 11), interval_label="long"
                ),
            ),
        )
        s_test = _obs("test_1", _utc(2025, 1, 11), hold_hours=24)

        all_obs = [s_clean, s_touch, s_ov, s_multi, s_test]

        # Inclusive endpoint default purges exact_touch as well as overlapping intervals
        p_inc = apply_purging_and_embargo(
            boundary=boundary,
            observations=all_obs,
            boundary_mode=OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
        )
        assert p_inc.train_sample_ids == ("clean_early",)
        assert "exact_touch" in p_inc.purged_train_sample_ids
        assert "multileg_overlap" in p_inc.purged_train_sample_ids
        assert "single_overlap" in p_inc.purged_train_sample_ids

        # Half-open mode retains non-overlapping boundary-adjacent s_touch, still purges overlaps
        p_ho = apply_purging_and_embargo(
            boundary=boundary,
            observations=all_obs,
            boundary_mode=OverlapBoundaryMode.HALF_OPEN,
        )
        assert p_ho.train_sample_ids == ("clean_early", "exact_touch")
        assert p_ho.test_sample_ids == ("test_1",)
        assert ValidationWarningCode.PURGING_APPLIED in p_ho.warnings

        # Check direct interval oracle boundary helpers
        iv_a = InformationInterval(start_utc=_utc(2025, 1, 1), end_utc=_utc(2025, 1, 5))
        iv_b = InformationInterval(start_utc=_utc(2025, 1, 5), end_utc=_utc(2025, 1, 8))
        assert intervals_overlap(iv_a, iv_b, boundary_mode=OverlapBoundaryMode.INCLUSIVE_ENDPOINTS)
        assert not intervals_overlap(iv_a, iv_b, boundary_mode=OverlapBoundaryMode.HALF_OPEN)

    def test_embargo_duration_and_observation_count_boundary_equality(self) -> None:
        # Expanding walk-forward where fold 0 test=[Jan 3, Jan 5) finishes, and fold 1 expands
        # train=[Jan 1, Jan 7) (passing right over post-eval window [Jan 5, Jan 7)).
        # Post-eval embargo of 24h after Jan 5 -> excludes [Jan 5 04:00, Jan 6 04:00] inclusively!
        obs = [_obs(f"d{i}", _utc(2025, 1, 1 + i), hold_hours=12) for i in range(9)]
        cfg_dur = WalkForwardConfig(
            validation_id="emb_dur",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=2 * 86_400,
            test_window_seconds=2 * 86_400,
            step_seconds=2 * 86_400,
            embargo=EmbargoConfig(mode=EmbargoMode.FIXED_DURATION, embargo_duration_seconds=86_400),
        )
        sched_dur = generate_walk_forward_folds(observations=obs, config=cfg_dur)
        # Fold 0 test=[Jan 3, Jan 5) (eval_end Jan 5) -> embargo covers [Jan 5 04:00, Jan 6 04:00]
        # Fold 2 (train=[Jan 1, Jan 7)) absorbs d4 (Jan 5) and d5 (Jan 6) and must embargo BOTH!
        f2 = sched_dur.folds[2]
        assert set(f2.embargoed_sample_ids) == {"d4", "d5"}

        # OBSERVATION_COUNT embargo == 1 excludes exactly d4 (1st post-eval obs) and retains d5
        cfg_cnt = WalkForwardConfig(
            validation_id="emb_cnt",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=2 * 86_400,
            test_window_seconds=2 * 86_400,
            step_seconds=2 * 86_400,
            embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=1),
        )
        sched_cnt = generate_walk_forward_folds(observations=obs, config=cfg_cnt)
        assert sched_cnt.folds[2].embargoed_sample_ids == ("d4",)
        assert "d5" in sched_cnt.folds[2].train_sample_ids


class TestSelectionAndLockedHoldout:
    """Controlled parameter selection, nested CV isolation & locked holdout governance."""

    def test_selection_blocks_test_partition_enforces_reuse_and_nested_isolation(self) -> None:
        base = _utc(2025, 1, 1)
        obs = [_obs(f"o{i}", base + timedelta(days=i), hold_hours=6) for i in range(16)]
        sched = generate_walk_forward_folds(
            observations=obs,
            config=WalkForwardConfig(
                validation_id="nest_outer",
                mode=WalkForwardMode.ROLLING,
                train_window_seconds=8 * 86_400,
                test_window_seconds=4 * 86_400,
                step_seconds=4 * 86_400,
            ),
        )
        cands = (
            ParameterCandidateSpec(
                candidate_id="cand_a", parameters={"k": "1"}, complexity_score=2
            ),
            ParameterCandidateSpec(
                candidate_id="cand_b", parameters={"k": "2"}, complexity_score=1
            ),
        )

        # Direct selection against TEST partition strictly forbidden
        with pytest.raises(SelectionContaminationError):
            run_controlled_parameter_selection(
                selection_id="illegal_test",
                candidates=cands,
                folds=sched.folds,
                evaluator=lambda _c, _f: Decimal("1"),
                criterion=SelectionCriterionConfig(metric_name="sharpe"),
                allowed_eval_role=FoldPartitionRole.TEST,
            )

        # Evaluator returns cand_b higher on validation, but we make cand_a look attractive ONLY on
        # outer test IDs to prove inner selection cannot peek at outer test folds!
        def _oracle_eval(cand: ParameterCandidateSpec, fold: PurgedFold) -> Decimal:
            if fold.test_sample_ids:
                # Outer test fold: cand_a gets 99, cand_b gets 5
                return Decimal("99") if cand.candidate_id == "cand_a" else Decimal("5")
            # Inner validation fold: cand_b wins (3 > 1)
            return Decimal("3") if cand.candidate_id == "cand_b" else Decimal("1")

        nested = run_nested_walk_forward_selection(
            nested_id="nested_1",
            outer_schedule=sched,
            observations=obs,
            candidates=cands,
            inner_train_window_seconds=4 * 86_400,
            inner_test_window_seconds=2 * 86_400,
            inner_step_seconds=2 * 86_400,
            evaluator=_oracle_eval,
            criterion=SelectionCriterionConfig(metric_name="sharpe"),
        )
        # Inner selection ALWAYS chose cand_b despite cand_a having score 99 on outer test!
        assert nested.distinct_selected_candidates == ("cand_b",)
        assert all(r.outer_test_score == Decimal("5") for r in nested.outer_fold_results)
        assert ValidationWarningCode.NESTED_SELECTION_USED in nested.warnings

        # Tie-breaking & validation reuse limit enforcement
        val_fold = PurgedFold(
            boundary=sched.folds[0].boundary.model_copy(
                update={
                    "validation_start_utc": _utc(2025, 1, 9),
                    "validation_end_utc": _utc(2025, 1, 11),
                    "test_start_utc": _utc(2025, 1, 11),
                    "test_end_utc": _utc(2025, 1, 13),
                }
            ),
            train_sample_ids=sched.folds[0].train_sample_ids,
            validation_sample_ids=("o8", "o9"),
            test_sample_ids=sched.folds[0].test_sample_ids,
        )
        hist_tb = run_controlled_parameter_selection(
            selection_id="tie_break",
            candidates=cands,
            folds=[val_fold],
            evaluator=lambda _c, _f: Decimal("1.5"),
            criterion=SelectionCriterionConfig(
                metric_name="sharpe",
                tie_break_policy=SelectionTieBreakPolicy.PREFER_LOWER_PARAMETER_COMPLEXITY,
                max_evaluations_per_validation_window=2,
            ),
        )
        assert hist_tb.winning_candidate_id == "cand_b"

        with pytest.raises(SelectionContaminationError, match="Repeated validation reuse"):
            run_controlled_parameter_selection(
                selection_id="too_many_peeks",
                candidates=cands,
                folds=[val_fold],
                evaluator=lambda _c, _f: Decimal("1.5"),
                criterion=SelectionCriterionConfig(
                    metric_name="sharpe", max_evaluations_per_validation_window=2
                ),
                prior_validation_eval_counts=dict(hist_tb.validation_window_eval_counts),
            )

    def test_locked_holdout_lifecycle_single_eval_repeat_block_and_tamper(
        self, tmp_path: Path
    ) -> None:
        base = _utc(2025, 1, 1)
        dev_obs = [_obs(f"d{i}", base + timedelta(days=i), hold_hours=12) for i in range(10)]
        hold_obs = [_obs(f"h{i}", base + timedelta(days=12 + i), hold_hours=12) for i in range(4)]
        proto = {"execution": "strict_l1", "slippage": "1x"}
        params = {"delta_target": "0.25"}

        spec = create_holdout_specification(
            holdout_id="ho_2025_q1",
            dataset_version="nse_v1",
            dev_observations=dev_obs,
            holdout_observations=hold_obs,
            dev_cutoff_utc=base + timedelta(days=12),
            holdout_start_utc=base + timedelta(days=12),
            holdout_end_utc=base + timedelta(days=20),
            selected_candidate_id="cand_b",
            selected_parameters=params,
            protocol_payload=proto,
        )
        reg = HoldoutRegistry(spec, created_clock_utc=base + timedelta(days=12))
        assert reg.state == HoldoutLifecycleState.LOCKED

        score, receipt = reg.evaluate_once(
            candidate_id="cand_b",
            parameters=params,
            protocol_payload=proto,
            holdout_observations=hold_obs,
            evaluator=lambda obs_seq: Decimal(len(obs_seq)),
            clock_utc=base + timedelta(days=21),
        )
        assert score == Decimal("4")
        reg_state_after: object = reg.state
        assert reg_state_after == HoldoutLifecycleState.EVALUATED
        assert "Process-level" in receipt.security_boundary_disclosure

        # Repeated holdout evaluation MUST be blocked & flagged!
        with pytest.raises(HoldoutContaminationError, match="Repeated holdout"):
            reg.evaluate_once(
                candidate_id="cand_b",
                parameters=params,
                protocol_payload=proto,
                holdout_observations=hold_obs,
                evaluator=lambda obs_seq: Decimal(len(obs_seq)),
                clock_utc=base + timedelta(days=22),
            )
        assert reg.contamination_detected is True
        reg_inv_state: object = reg.state
        assert reg_inv_state == HoldoutLifecycleState.INVALIDATED

        # Post-freeze parameter modification is blocked even before evaluation
        reg2 = HoldoutRegistry(spec, created_clock_utc=base + timedelta(days=12))
        with pytest.raises(HoldoutContaminationError, match="modification"):
            reg2.evaluate_once(
                candidate_id="cand_b",
                parameters={"delta_target": "0.30"},  # tampered parameter!
                protocol_payload=proto,
                holdout_observations=hold_obs,
                evaluator=lambda obs_seq: Decimal(len(obs_seq)),
                clock_utc=base + timedelta(days=21),
            )

        # Persistence & tamper detection
        p = save_holdout_receipt_json(receipt, tmp_path / "ho_receipt.json", base_dir=tmp_path)
        assert load_holdout_receipt_json(p, base_dir=tmp_path) == receipt
        raw = json.loads(p.read_text(encoding="utf-8"))
        raw["receipt"]["evaluation_count"] = 0
        p.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValidationPersistenceError, match="SHA-256"):
            load_holdout_receipt_json(p, base_dir=tmp_path)


class TestLeakageDiagnostics:
    """Adversarial leakage scanner for overlap, future label, preprocessing, benchmark & clock."""

    def test_detects_every_configured_leakage_vector(self, tmp_path: Path) -> None:
        base = _utc(2025, 1, 1)
        obs = [_obs(f"o{i}", base + timedelta(days=i), hold_hours=12) for i in range(10)]
        sched = generate_walk_forward_folds(
            observations=obs,
            config=WalkForwardConfig(
                validation_id="clean_wf",
                mode=WalkForwardMode.ROLLING,
                train_window_seconds=4 * 86_400,
                test_window_seconds=2 * 86_400,
                step_seconds=2 * 86_400,
                holdout_start_utc=base + timedelta(days=10),
            ),
        )
        # Clean audit passes with 0 findings
        clean_rep = detect_validation_leakage(audit_id="ok", schedule=sched, observations=obs)
        assert clean_rep.passed is True
        assert clean_rep.total_findings == 0

        # Contaminated fold (manually inject overlapping sample & future label + preprocessing leak)
        bad_obs = list(obs)
        # Future label leaking past eval_start for o3 inside fold 0!
        bad_obs[3] = _obs(
            "o3", base + timedelta(days=3), hold_hours=72
        )  # ends day 6 > test_start day 4
        # Duplicate sample in test & train
        f0_bad = sched.folds[0].model_copy(
            update={"test_sample_ids": (*sched.folds[0].test_sample_ids, "o0")}
        )
        sched_bad = sched.model_copy(update={"folds": (f0_bad, *sched.folds[1:])})

        # Contaminated preprocessing fitted on full dataset / test window
        prep_bad = PreprocessingFitRecord(
            transform_id="iv_zscore",
            transform_kind="standard_scaler",
            fitted_on_partition=FoldPartitionRole.TEST,
            fold_id=sched.folds[0].boundary.fold_id,
            fitted_start_utc=base,
            fitted_end_utc=base + timedelta(days=6),
            data_max_available_at_utc=base + timedelta(days=6),
            feature_names=("iv",),
        )
        bm_leak = BenchmarkObservation(
            timestamp_utc=base + timedelta(days=12),
            available_at_utc=base + timedelta(days=12),
            level=Decimal("22000"),
            currency="INR",
            source="idx",
        )
        store = SQLiteHistoricalStore(tmp_path / "causal_check.sqlite")
        try:
            clk = SimulationClock(base + timedelta(days=20))
            cv = CausalDataView(store, clk)
            diag = detect_validation_leakage(
                audit_id="leaky_audit",
                schedule=sched_bad,
                observations=bad_obs,
                preprocessing_fits=[prep_bad],
                benchmark_observations=[bm_leak],
                benchmark_allowed_cutoff_utc=base + timedelta(days=10),
                causal_view=cv,
                expected_causal_cutoff_utc=base + timedelta(days=10),
            )
            types_seen = {f.leakage_type for f in diag.findings}
            assert LeakageType.TRAIN_TEST_CONTAMINATION in types_seen
            assert LeakageType.LABEL_LEAKAGE in types_seen
            assert LeakageType.PREPROCESSING_CONTAMINATION in types_seen
            assert LeakageType.BENCHMARK_LEAKAGE in types_seen
            assert LeakageType.OUT_OF_FOLD_ACCESS in types_seen
            assert diag.passed is False

            with pytest.raises(LeakageDetectionError):
                detect_validation_leakage(
                    audit_id="strict_stop",
                    schedule=sched_bad,
                    observations=bad_obs,
                    raise_on_critical=True,
                )
            assert (
                audit_causal_view_boundary(
                    causal_view=cv, fold_cutoff_utc=base + timedelta(days=20)
                )
                is None
            )
        finally:
            store.close()


class TestStatisticsAndReporting:
    """Independent DSR, BH/BY FDR, block bootstrap & stitched Phase 10.7 validation reports."""

    def test_dsr_fdr_and_block_bootstrap_hand_oracles(self) -> None:
        # 1. Inverse standard normal oracle against certified core.pricing.standard_normal_cdf
        for p in (Decimal("0.01"), Decimal("0.1"), Decimal("0.5"), Decimal("0.9"), Decimal("0.99")):
            z = inverse_standard_normal_cdf(p)
            assert abs(standard_normal_cdf(z) - p) < Decimal("1e-22")

        with pytest.raises(ValidationStatisticalError):
            inverse_standard_normal_cdf(Decimal("1"))

        # 2. Deflated Sharpe Ratio B&LdP (2014) exact oracle:
        # SR=0.25, T=100, N=10, V=0.01, g3=-0.5, e4=3.0 (raw kurt=6.0 -> (e4+2)/4 = 1.25)
        dsr = compute_deflated_sharpe_ratio(
            observed_periodic_sharpe=Decimal("0.25"),
            sample_size=100,
            num_trials=10,
            trial_sharpe_variance=Decimal("0.01"),
            sample_skewness=Decimal("-0.5"),
            sample_excess_kurtosis=Decimal("3"),
            average_trial_correlation=Decimal("0.2"),
        )
        gamma = Decimal("0.577215664901532860606512090082402431042159335939923598805767")
        exp_m1 = Decimal("0.367879441171442321595523770161460867445811131031767834507837")
        with isolated_validation_decimal_context():
            z1 = inverse_standard_normal_cdf(Decimal("0.9"))
            z2 = inverse_standard_normal_cdf(Decimal("1") - (exp_m1 / Decimal("10")))
            exp_sr0 = Decimal("0.1") * ((Decimal("1") - gamma) * z1 + gamma * z2)
            denom = pure_decimal_sqrt(
                Decimal("1")
                - Decimal("-0.5") * Decimal("0.25")
                + Decimal("1.25") * Decimal("0.0625")
            )
            exp_z = (Decimal("0.25") - exp_sr0) * pure_decimal_sqrt(Decimal("99")) / denom
            exp_prob = standard_normal_cdf(exp_z)

        assert dsr.expected_max_null_sharpe.value is not None
        assert abs(dsr.expected_max_null_sharpe.value - exp_sr0) < Decimal("1e-22")
        assert dsr.deflated_sharpe_probability.value is not None
        assert abs(dsr.deflated_sharpe_probability.value - exp_prob) < Decimal("1e-22")
        # N_eff = 1 + 9 * (1 - 0.2) = 8.2
        assert dsr.effective_num_trials == Decimal("8.2")

        # 3. Benjamini-Hochberg exact hand oracle: [0.005, 0.04, 0.02, 0.20] -> m=4
        # Sorted: (h1: 0.005, r=1 -> 4*0.005/1 = 0.02)
        #         (h3: 0.02,  r=2 -> 4*0.02/2  = 0.04)
        #         (h2: 0.04,  r=3 -> 4*0.04/3  = 0.05333...)
        #         (h4: 0.20,  r=4 -> 4*0.20/4  = 0.20)
        fdr_bh = compute_benjamini_hochberg_fdr(
            p_values=[
                ("h1", Decimal("0.005")),
                ("h2", Decimal("0.04")),
                ("h3", Decimal("0.02")),
                ("h4", Decimal("0.20")),
            ],
            alpha=Decimal("0.05"),
        )
        assert fdr_bh.rejected_count == 2  # h1 (0.02 <= 0.05) and h3 (0.04 <= 0.05)!
        assert fdr_bh.results[0].adjusted_q_value == Decimal("0.02")
        assert fdr_bh.results[2].adjusted_q_value == Decimal("0.04")
        assert abs(fdr_bh.results[1].adjusted_q_value - (Decimal("0.16") / Decimal("3"))) < Decimal(
            "1e-25"
        )

        # BY conservative factor = 1 + 1/2 + 1/3 + 1/4 = 25/12 -> 0.02 * 25/12 = 0.5/12 = 0.04166...
        fdr_by = compute_benjamini_hochberg_fdr(
            p_values=[
                ("h1", Decimal("0.005")),
                ("h2", Decimal("0.04")),
                ("h3", Decimal("0.02")),
                ("h4", Decimal("0.20")),
            ],
            alpha=Decimal("0.05"),
            dependence_mode=MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE,
        )
        assert fdr_by.rejected_count == 1  # only h1 survives BY correction!

        # 4. Deterministic stationary & circular block bootstrap CI
        rets = [Decimal("0.01") if i % 3 != 0 else Decimal("-0.008") for i in range(18)]
        b1 = compute_block_bootstrap_ci(
            periodic_returns=rets,
            method=BootstrapMethod.STATIONARY_GEOMETRIC,
            mean_block_length=3,
            num_resamples=40,
            seed=123,
        )
        b2 = compute_block_bootstrap_ci(
            periodic_returns=rets,
            method=BootstrapMethod.STATIONARY_GEOMETRIC,
            mean_block_length=3,
            num_resamples=40,
            seed=123,
        )
        assert b1 == b2
        assert b1.mean_return_ci.lower_bound.value is not None
        assert b1.mean_return_ci.upper_bound.value is not None
        assert b1.mean_return_ci.lower_bound.value <= b1.mean_return_ci.upper_bound.value

        b_circ = compute_block_bootstrap_ci(
            periodic_returns=rets,
            method=BootstrapMethod.CIRCULAR_FIXED,
            mean_block_length=4,
            num_resamples=40,
            seed=123,
        )
        assert b_circ.max_drawdown_ci.lower_bound.value is not None
        assert b_circ.max_drawdown_ci.lower_bound.value >= Decimal("0")

    def test_fold_and_stitched_oos_report_oracle_and_tamper_guards(self, tmp_path: Path) -> None:
        base = _utc(2025, 1, 1)
        obs = [_obs(f"s{i}", base + timedelta(days=i), hold_hours=6) for i in range(7)]
        sched = generate_walk_forward_folds(
            observations=obs,
            config=WalkForwardConfig(
                validation_id="wf_rep",
                mode=WalkForwardMode.ROLLING,
                train_window_seconds=2 * 86_400,
                test_window_seconds=2 * 86_400,
                step_seconds=2 * 86_400,
            ),
        )
        ef = _utc(2025, 1, 1, 0, 0)
        cid = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1"
        con = HistoricalOptionContract(
            instrument=HistoricalInstrumentVersion(
                canonical_instrument_id=cid,
                underlying_id="NIFTY",
                exchange="NSE",
                segment="NFO",
                instrument_kind=InstrumentKind.OPTION,
                trading_symbol="NIFTY25MAR22000CE",
                currency="INR",
                status=InstrumentStatus.ACTIVE,
                effective_from_utc=ef,
                available_at_utc=ef,
                multiplier=Decimal("50"),
                tick_size=Decimal("0.05"),
                freeze_quantity=Decimal("1800"),
                source_provider="nse",
            ),
            underlying_instrument_id="NIFTY",
            option_type=OptionType.CALL,
            strike_price=Decimal("22000"),
            expiration_date=date(2025, 3, 27),
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH,
            lot_size=Decimal("1"),
            contract_multiplier=Decimal("50"),
            currency="INR",
            expiry_cadence=ExpiryCadence.MONTHLY,
            listed_at_utc=ef,
        )

        def _zero_fee_report(
            oid: str, fid: str, side: OrderSide, px: str, ts: datetime
        ) -> ExecutionReport:
            p = Decimal(px)
            gross = p * Decimal("50")
            ord_r = OrderRequest(
                order_id=oid,
                canonical_instrument_id=cid,
                side=side,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.IOC,
                quantity=Decimal("1"),
                decision_timestamp_utc=ts,
                currency="INR",
            )
            fill = FillRecord(
                fill_id=fid,
                order_id=oid,
                canonical_instrument_id=cid,
                side=side,
                filled_quantity=Decimal("1"),
                fill_price=p,
                contract_multiplier=Decimal("50"),
                gross_notional_value=gross,
                pricing=FillPricingBreakdown(
                    quote_basis=ExecutionQuoteBasis.OBSERVED_TWO_SIDED_L1,
                    anchor_price=p,
                    latency_slippage_per_unit=Decimal("0"),
                    depth_impact_per_unit=Decimal("0"),
                    fallback_spread_per_unit=Decimal("0"),
                    raw_execution_price=p,
                    tick_size=Decimal("0.05"),
                    rounded_fill_price=p,
                    rounding_adjustment_per_unit=Decimal("0"),
                    liquidity_source=LiquiditySourceKind.OBSERVED_L1_SIZE,
                    quote_timestamp_utc=ts,
                    quote_available_at_utc=ts,
                ),
                fee_breakdown=TransactionCostBreakdown(
                    schedule_id="ZERO",
                    fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
                    side=side,
                    currency="INR",
                    premium_turnover=gross,
                    total_charges=Decimal("0"),
                ),
                net_cash_impact=-gross if side == OrderSide.BUY else gross,
                currency="INR",
                executed_at_utc=ts,
            )
            return ExecutionReport(
                order_state=OrderStateSnapshot(
                    order=ord_r,
                    status=OrderStatus.FILLED,
                    submitted_at_utc=ts,
                    accepted_at_utc=ts,
                    terminal_at_utc=ts,
                    requested_quantity=Decimal("1"),
                    cumulative_filled_quantity=Decimal("1"),
                    remaining_quantity=Decimal("0"),
                    average_fill_price=p,
                    fills=(fill,),
                ),
                fills=(fill,),
                total_fees=Decimal("0"),
                total_gross_notional=gross,
                total_net_cash_impact=fill.net_cash_impact,
            )

        # Fold 0 test [Jan 3, Jan 5): 10000 -> buy@100, sell@120 -> +1000 profit (+10%)
        a0_clean = FourLedgerAccountant(
            account_id="f0_c",
            initial_capital=Decimal("10000"),
            base_currency="INR",
            opened_at_utc=base + timedelta(days=2),
        )
        a0_clean.register_contract(con)
        a0_clean.mark_to_market(as_of_utc=base + timedelta(days=2))
        a0_clean.ingest_execution_report(
            report=_zero_fee_report(
                "o0b", "f0b", OrderSide.BUY, "100", base + timedelta(days=2, hours=1)
            ),
            contract=con,
        )
        a0_clean.ingest_execution_report(
            report=_zero_fee_report("o0s", "f0s", OrderSide.SELL, "120", base + timedelta(days=3)),
            contract=con,
        )
        a0_clean.mark_to_market(as_of_utc=base + timedelta(days=3))

        # Fold 1 test [Jan 5, Jan 7): 10000 -> buy@100, sell@90 -> -500 loss (-5%)
        a1_clean = FourLedgerAccountant(
            account_id="f1_c",
            initial_capital=Decimal("10000"),
            base_currency="INR",
            opened_at_utc=base + timedelta(days=4),
        )
        a1_clean.register_contract(con)
        a1_clean.mark_to_market(as_of_utc=base + timedelta(days=4))
        a1_clean.ingest_execution_report(
            report=_zero_fee_report(
                "o1b", "f1b", OrderSide.BUY, "100", base + timedelta(days=4, hours=1)
            ),
            contract=con,
        )
        a1_clean.ingest_execution_report(
            report=_zero_fee_report("o1s", "f1s", OrderSide.SELL, "90", base + timedelta(days=5)),
            contract=con,
        )
        a1_clean.mark_to_market(as_of_utc=base + timedelta(days=5))

        rep0 = generate_performance_report(report_id="p_f0", accountant=a0_clean)
        rep1 = generate_performance_report(report_id="p_f1", accountant=a1_clean)
        leak_rep = detect_validation_leakage(
            audit_id="wf_rep_leak", schedule=sched, observations=obs
        )

        val_rep = generate_walk_forward_validation_report(
            report_id="master_val_108",
            schedule=sched,
            fold_inputs=[
                (sched.folds[0], rep0, "base_1x_l1"),
                (sched.folds[1], rep1, "base_1x_l1"),
            ],
            leakage_report=leak_rep,
        )
        # Stitched TWR = (1 + 0.10)*(1 - 0.05) - 1 = 0.045 exactly!
        assert val_rep.stitched_oos_cumulative_twr.value == Decimal("0.045")
        assert val_rep.stitched_oos_max_drawdown.value == Decimal("0.05")
        assert val_rep.worst_fold_twr_return.value == Decimal("-0.05")
        assert val_rep.best_fold_twr_return.value == Decimal("0.1")
        assert val_rep.median_fold_twr_return.value == Decimal("0.025")
        assert val_rep.aggregate_total_pnl == Decimal("500")
        assert val_rep.aggregate_closed_trades == 2

        # Save, load & SHA-256 tamper verification
        p = save_validation_report_json(val_rep, tmp_path / "val_rep.json", base_dir=tmp_path)
        assert load_validation_report_json(p, base_dir=tmp_path) == val_rep
        assert serialize_validation_report_json(val_rep)
        raw = json.loads(p.read_text(encoding="utf-8"))
        raw["report"]["aggregate_total_pnl"] = "999999"
        p.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValidationPersistenceError, match="SHA-256"):
            load_validation_report_json(p, base_dir=tmp_path)

        # Overlapping outer test folds MUST suppress stitched OOS compounding
        ov_sched = generate_walk_forward_folds(
            observations=obs,
            config=WalkForwardConfig(
                validation_id="wf_ov",
                mode=WalkForwardMode.ROLLING,
                train_window_seconds=2 * 86_400,
                test_window_seconds=2 * 86_400,
                step_seconds=1 * 86_400,
            ),
        )
        ov_rep = generate_walk_forward_validation_report(
            report_id="ov_val",
            schedule=ov_sched,
            fold_inputs=[
                (ov_sched.folds[0], rep0, "base_1x"),
                (ov_sched.folds[1], rep1, "base_1x"),
            ],
            leakage_report=leak_rep,
        )
        assert (
            ov_rep.stitched_oos_cumulative_twr.status
            == MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE
        )


class TestAudit1AndAudit2ValidationOracles:
    """Audit 1 remediation verification & Stage 9 independent statistical/3-way oracles."""

    def test_audit1_regressions_3way_purging_duplicate_fold_and_gap_label_cutoff(self) -> None:
        # 1. M-03: 3-way (Train -> Gap -> Validation -> Gap -> Test) + strict train label cutoff
        t0 = _utc(2025, 1, 1)
        # Train window [Jan 1, Jan 5), Gap [Jan 5, Jan 6), Val [Jan 6, Jan 8), Gap [Jan 8, Jan 9),
        # Test [Jan 9, Jan 11)
        b3 = FoldBoundary(
            fold_index=0,
            fold_id="three_way_0",
            mode=WalkForwardMode.ROLLING,
            train_start_utc=t0,
            train_end_utc=t0 + timedelta(days=4),
            validation_start_utc=t0 + timedelta(days=5),
            validation_end_utc=t0 + timedelta(days=7),
            test_start_utc=t0 + timedelta(days=8),
            test_end_utc=t0 + timedelta(days=10),
        )
        obs = [
            _obs("tr_clean", t0 + timedelta(days=1), hold_hours=12),
            # Released during gap (Jan 5 16:00 > train_end Jan 5 04:00, < val_start Jan 6 04:00):
            _obs("tr_gap_lbl", t0 + timedelta(days=3, hours=12), hold_hours=24),
            # Val obs overlapping Test [Jan 9, Jan 11):
            _obs("val_overlap", t0 + timedelta(days=6), hold_hours=96),
            _obs("val_clean", t0 + timedelta(days=5, hours=12), hold_hours=12),
            _obs("test_obs", t0 + timedelta(days=8, hours=12), hold_hours=12),
        ]
        res = apply_purging_and_embargo(
            boundary=b3,
            observations=obs,
            enforce_train_end_label_cutoff=True,
        )
        assert res.train_sample_ids == ("tr_clean",)
        assert res.future_label_excluded_sample_ids == ("tr_gap_lbl",)
        assert res.validation_sample_ids == ("val_clean",)
        val_rec = {r.sample_id: r for r in res.exclusion_records}["val_overlap"]
        assert val_rec.reason in {
            ExclusionReason.PURGED_OVERLAPPING_INFO,
            ExclusionReason.EXCLUDED_FUTURE_LABEL_AVAILABILITY,
        }

        # 2. M-01: Nested selection rejects duplicate candidate_id immediately upfront
        sched = generate_walk_forward_folds(
            observations=[_obs(f"n{i}", t0 + timedelta(days=i), hold_hours=6) for i in range(8)],
            config=WalkForwardConfig(
                validation_id="n_dup",
                mode=WalkForwardMode.ROLLING,
                train_window_seconds=4 * 86_400,
                test_window_seconds=2 * 86_400,
                step_seconds=2 * 86_400,
            ),
        )
        dup_cands = (
            ParameterCandidateSpec(candidate_id="dup_c", parameters={"p": "1"}),
            ParameterCandidateSpec(candidate_id="dup_c", parameters={"p": "2"}),
        )
        with pytest.raises(SelectionContaminationError, match="Duplicate"):
            run_nested_walk_forward_selection(
                nested_id="nd",
                outer_schedule=sched,
                observations=[
                    _obs(f"n{i}", t0 + timedelta(days=i), hold_hours=6) for i in range(8)
                ],
                candidates=dup_cands,
                inner_train_window_seconds=2 * 86_400,
                inner_test_window_seconds=1 * 86_400,
                inner_step_seconds=1 * 86_400,
                evaluator=lambda _c, _f: Decimal("1"),
                criterion=SelectionCriterionConfig(metric_name="s"),
            )

        # 3. M-02: Report rejects duplicate fold_id & out-of-schedule fold_id
        acct = FourLedgerAccountant(
            account_id="a_dup",
            initial_capital=Decimal("1000"),
            base_currency="INR",
            opened_at_utc=t0,
        )
        acct.mark_to_market(as_of_utc=t0)
        rep = generate_performance_report(report_id="p_dup", accountant=acct)
        leak_ok = detect_validation_leakage(audit_id="lk_ok", schedule=sched, observations=[])
        with pytest.raises(ValidationError, match="Duplicate fold_id"):
            generate_walk_forward_validation_report(
                report_id="dup_fid",
                schedule=sched,
                fold_inputs=[
                    (sched.folds[0], rep, "base"),
                    (sched.folds[0], rep, "base"),
                ],
                leakage_report=leak_ok,
            )
        foreign_fold = sched.folds[0].model_copy(
            update={"boundary": sched.folds[0].boundary.model_copy(update={"fold_id": "foreign"})}
        )
        with pytest.raises(ValidationError, match="does not belong"):
            generate_walk_forward_validation_report(
                report_id="foreign_fid",
                schedule=sched,
                fold_inputs=[(foreign_fold, rep, "base")],
                leakage_report=leak_ok,
            )

    def test_audit2_independent_dsr_edge_gates_fdr_ties_and_bootstrap_zero_variance(self) -> None:
        # 1. T=3 DSR suppression & N=1 zero null hurdle
        dsr_t3 = compute_deflated_sharpe_ratio(
            observed_periodic_sharpe=Decimal("0.3"),
            sample_size=3,
            num_trials=5,
            trial_sharpe_variance=Decimal("0.01"),
        )
        assert (
            dsr_t3.deflated_sharpe_probability.status
            == MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE
        )
        dsr_n1 = compute_deflated_sharpe_ratio(
            observed_periodic_sharpe=Decimal("0.2"),
            sample_size=50,
            num_trials=1,
            trial_sharpe_variance=Decimal("0"),
        )
        assert dsr_n1.expected_max_null_sharpe.value == Decimal("0")
        assert dsr_n1.deflated_sharpe_probability.value is not None

        # 2. Asymmetric high-kurtosis independent DSR recalculation (N=25, SR=0.18, V=0.008)
        dsr_hi = compute_deflated_sharpe_ratio(
            observed_periodic_sharpe=Decimal("0.18"),
            sample_size=80,
            num_trials=25,
            trial_sharpe_variance=Decimal("0.008"),
            sample_skewness=Decimal("-0.8"),
            sample_excess_kurtosis=Decimal("5.0"),
        )
        gamma = Decimal("0.577215664901532860606512090082402431042159335939923598805767")
        exp_m1 = Decimal("0.367879441171442321595523770161460867445811131031767834507837")
        with isolated_validation_decimal_context():
            z1 = inverse_standard_normal_cdf(Decimal("1") - Decimal("1") / Decimal("25"))
            z2 = inverse_standard_normal_cdf(Decimal("1") - exp_m1 / Decimal("25"))
            sr0_ref = pure_decimal_sqrt(Decimal("0.008")) * (
                (Decimal("1") - gamma) * z1 + gamma * z2
            )
            # (5.0 + 2) / 4 = 1.75
            den_ref = pure_decimal_sqrt(
                Decimal("1")
                - Decimal("-0.8") * Decimal("0.18")
                + Decimal("1.75") * Decimal("0.0324")
            )
            prob_ref = standard_normal_cdf(
                (Decimal("0.18") - sr0_ref) * pure_decimal_sqrt(Decimal("79")) / den_ref
            )
        assert dsr_hi.deflated_sharpe_probability.value is not None
        assert abs(dsr_hi.deflated_sharpe_probability.value - prob_ref) < Decimal("1e-22")

        # 3. Duplicate p-values tie invariance in Benjamini-Hochberg: [0.01, 0.01, 0.04]
        # m=3 -> rank 1 gets 3*0.01/1 = 0.03, clamped down by rank 2's 3*0.01/2 = 0.015!
        fdr_tie = compute_benjamini_hochberg_fdr(
            p_values=[("a", Decimal("0.01")), ("b", Decimal("0.01")), ("c", Decimal("0.04"))],
            alpha=Decimal("0.05"),
        )
        assert fdr_tie.results[0].adjusted_q_value == Decimal("0.015")
        assert fdr_tie.results[1].adjusted_q_value == Decimal("0.015")
        assert fdr_tie.results[2].adjusted_q_value == Decimal("0.04")

        # 4. Constant-return bootstrap sets periodic_sharpe CI cleanly to UNDEFINED_ZERO_DENOMINATOR
        boot_zero = compute_block_bootstrap_ci(
            periodic_returns=[Decimal("0.01")] * 10,
            mean_block_length=2,
            num_resamples=20,
            seed=99,
        )
        assert (
            boot_zero.periodic_sharpe_ci.point_estimate.status
            == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        )
        assert boot_zero.max_drawdown_ci.upper_bound.value == Decimal("0")

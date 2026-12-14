# ===- act/back_end/bab/bab.py - BaB Verification Engine -----------------====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.
# ===---------------------------------------------------------------------====#
#
# Purpose:
#   Single-property BaB. RootPresolver admits the initial cover. _Search checks
#   WaveBounder's results and dispatches BranchWave to choose splits.
#   WaveTransaction owns commit and recovery. ClimbSession reuses certificates.
#
# ===---------------------------------------------------------------------====#

from __future__ import annotations

import logging
import math
import time
from contextlib import nullcontext
from functools import wraps
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Protocol, Union, cast

import torch

from act.config.config import (
    BaBConfig,
    DualConfig,
    TOP_K_BOUNDINGS,
    TOP_K_INCOMPATIBLE_BOUNDINGS,
    VALID_BOUNDINGS,
    VALID_SOLVER_TIERS,
)
from act.back_end.bab.child_policy import ChildPolicy
from act.back_end.bab.node import (
    _shared_box,
    slice_bounds_dict,
    SubproblemBatch,
    slice_branching_state,
    split_input,
    split_neurons,
    tensor_storage_bytes,
)
from act.back_end.bab.climb import ClimbMetrics, ClimbSession
from act.back_end.dual_tf.kernels import fast_kernels
from act.back_end.bab.climb_profile import CudaWaveSyncs, FrontierCopies
from act.back_end.bab.frontier import FrontierShape, TensorFrontier
from act.back_end.bab.frontier_columns import ColumnPlan
from act.back_end.bab.frontier_pool import SlabTopKBounding
from act.back_end.bab.frontier_wave import WaveBlocks
from act.pipeline.gui import act_gui as _gui
from act.pipeline.gui.bab_gui import BaBProgressEmitter
from act.back_end.bab.frontier_memory import (
    BudgetOutOfMemory, FrontierMemoryPlanner, allow_per_class_alpha, allow_warm_state,
    auto_initial_batch, auto_recalibrate_batch,
)
from act.back_end.bab.branching.branching import (
    BranchingStrategy, SplitDecision,
    _assert_witness_residual_decision_unstable as _assert_witness_residual_decision_unstable,
    _build_branching_strategy,
)
from act.back_end.bab.branching.multi_split import (
    _multi_split_from_decision,
    gain_tested_decision,
    lanes_with_relu_candidates,
)
from act.back_end.bab.branching.filtered import ProbePolicy
from act.back_end.bab.branching.bounding import (
    BoundingStrategy,
    RandomBounding,
    TopKBounding,
    DiverseTopKBounding,
    MCTSBounding,
    OrderFunction,
    DepthLowerBoundOrder,
    GreedyOrder,
    SAOrder,
)

from act.back_end.core import Bounds, Layer, Net
from act.back_end.dual_tf.tf_forward import compute_forward_bounds, refresh_bounds
from act.back_end.layer_schema import LayerKind
from act.util.counterexample import validate_counterexamples
from act.back_end.solver.solver_base import Solver, SolveStatus
from act.back_end.solver.solver_dual import (
    DualBatchResult,
    _variable_index,
    RelationTerm,
    DualSolver,
    _alpha_tree_select_spec_rows as _alpha_tree_select_spec_rows,
    _alpha_tree_leaves,
    unproven_spec_rows,
)
from act.back_end.verifier import (
    gather_input_spec_layers,
    get_assert_layer,
    find_entry_layer_id,
    seed_from_input_specs,
)
from act.front_end.specs import OutKind, OutputSpec
from act.util.stats import VerifyStatus, VerifyResult

# Preserve previous helper import paths for experiment scripts and tests.
from act.back_end.bab.root_presolve import (
    PreparedRoot, RootPresolver, SearchBudget, _queue_endpoint as _queue_endpoint,
    _replayed_bounds as _replayed_bounds, _select_spec_rows as _select_spec_rows,
)
from act.back_end.bab.wave_branching import (
    BranchPlan, BranchWave, _assert_multi_split_invariants,
    _neuron_branching_supported, _witness_residual_branching_active,
    _gain_probe_count as _gain_probe_count, _keep_branch_lanes as _keep_branch_lanes,
)
from act.back_end.bab.wave_bounds import (
    BoundWave as _BoundWave, WaveBounder, limit_alpha_layout, output_spec,
    reuse_root_bounds, save_warm_state,
)
from act.back_end.bab.wave_transaction import SearchFrontier, SplitChildren, WaveTransaction
log = logging.getLogger(__name__)

_monotonic = time.monotonic


def _build_bounding(
    bounding: str,
    *,
    depth_weight: float = 1.0,
    bound_weight: float = 1.0,
    cooling_rate: float = 0.99,
    mcts_exploration: float = 1.0,
    mcts_lambda: float = 0.5,
    mcts_virtual_loss: float = 1.0,
    top_k: int = 0,
) -> BoundingStrategy:
    if bounding not in VALID_BOUNDINGS:
        raise ValueError(
            f"Unknown bounding={bounding!r}. Valid: {VALID_BOUNDINGS}."
        )
    if top_k > 0 and bounding in TOP_K_INCOMPATIBLE_BOUNDINGS:
        raise ValueError(
            f"top_k={top_k} is not supported by bounding={bounding!r}: it does not "
            f"rank the pool by an order function. Use one of "
            f"{TOP_K_BOUNDINGS}, or leave top_k=0 (unbounded)."
        )
    if bounding == "random":
        return RandomBounding()
    if bounding == "diverse_split_signs":
        return DiverseTopKBounding(
            DepthLowerBoundOrder(depth_weight=depth_weight, bound_weight=bound_weight),
            k=top_k,
        )
    # MCTS pins depth_bound_blend: W2 replaces its scoring with UCB1, so the order is moot.
    order_name = "depth_bound_blend" if bounding == "mcts" else bounding
    order: OrderFunction
    if order_name == "depth_bound_blend":
        order = DepthLowerBoundOrder(depth_weight=depth_weight, bound_weight=bound_weight)
    elif order_name == "greedy":
        order = GreedyOrder()
    elif order_name == "annealed":
        order = SAOrder(cooling_rate=cooling_rate)
    else:
        raise ValueError(f"No order registered for bounding {bounding!r}")
    if bounding == "mcts":
        return MCTSBounding(
            order,
            exploration=mcts_exploration,
            lambda_=mcts_lambda,
            virtual_loss=mcts_virtual_loss,
        )
    return TopKBounding(order, k=top_k)


# ---------------------------------------------------------------------------
# BaB engine
# ---------------------------------------------------------------------------


def _net_bound_elements(net: Net) -> int:
    """Total bound-carrying variables; a proxy for per-lane memory cost."""
    return sum(len(l.out_vars) for l in net.layers if l.out_vars)


def _terminal_input_axes(batch: SubproblemBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose only cuts whose midpoint is finite and strictly inside the box."""
    midpoint = (batch.lb + batch.ub) / 2
    valid = torch.isfinite(midpoint) & (midpoint > batch.lb) & (midpoint < batch.ub)
    widths = batch.widths().masked_fill(~valid, -torch.inf)
    return valid.any(1), widths.argmax(1)


@torch.profiler.record_function("climb::bound")
def _solve_dual_batch(
    *,
    net: Net,
    assert_layer: Layer,
    batched_bounds: Bounds,
    k_actual: int,
    batch: SubproblemBatch,
    config: BaBConfig,
    dual_config: DualConfig,
    optimize: bool,
    keep_rows: Optional[torch.Tensor] = None,
    root_bounds_dict: Optional[Dict[int, Bounds]] = None,
    round_policy: Optional[Any] = None,
    time_cap: Optional[float] = None,
    memory_planner: Optional[FrontierMemoryPlanner] = None,
    climb_metrics: Optional[ClimbMetrics] = None,
    relations: Optional[RelationTerm] = None,
    fixed_slopes=None,
    phase_cache=None,
    retain_root_alpha: bool = False,
) -> DualBatchResult:
    """Prepare BaB-specific bounds/state policy, then call ``DualSolver``.

    ``relations`` adds the root relation term, warm-starting each lane's
    multipliers from ``batch.incremental_lambda``.
    """
    if batch.spec_rows is not None:
        keep_rows = batch.spec_rows
    solver = DualSolver()
    # A mixed pool may pad absent alpha leaves. Padding is storage, not a
    # certificate or a valid optimizer initialization: solve such waves cold.
    if (batch.warm_state_present is not None
            and not bool(batch.warm_state_present.all())):
        batch.incremental_alpha = None
        batch.incremental_eta = None
        batch.incremental_lambda = None
    call_started = _monotonic() if time_cap is not None else 0.0

    def _remaining_cap() -> Optional[float]:
        if time_cap is None:
            return None
        return max(0.0, time_cap - (_monotonic() - call_started))

    # Reused root boxes have no lane-matched symbolic frame.
    forward_frame = None
    input_split_child = (
        batch.depths.numel() > 0
        and bool((batch.depths.max() > 0).item())
        and not batch.split_signs
    )
    if input_split_child:
        root_bounds_dict = None
    if root_bounds_dict is not None:
        bounds_dict, base_reference_bounds = reuse_root_bounds(
            net, batch, batched_bounds, root_bounds_dict, k_actual, config, dual_config,
            solver, round_policy,
        )
    else:
        bounds_dict, forward_frame, _ = compute_forward_bounds(
            net,
            batched_bounds.lb,
            batched_bounds.ub,
            forward_lin_max_perturbed=dual_config.forward_lin_max_perturbed,
        )
        base_reference_bounds = bounds_dict

    if phase_cache is not None:
        bounds_dict = phase_cache.tighten(bounds_dict, batch.split_signs)
    out_spec = output_spec(assert_layer, batched_bounds)
    eta_enabled = config.solver_tier == "dual_alpha_eta"
    is_child_batch = (
        bool((batch.depths > 0).all().item()) if batch.depths.numel() else False
    )
    n_iters = dual_config.n_iters
    if optimize and is_child_batch and config.child_n_iters > 0:
        n_iters = config.child_n_iters
    elif (
        optimize
        and not is_child_batch
        and config.root_warm_n_iters > 0
        and dual_config.incremental_start_enabled
        and batch.incremental_alpha is not None
        and batch.warm_state_present is not None
        and bool(batch.warm_state_present.all())
    ):
        # Root lanes warm-started from the root presolve resume an optimization
        # that already ran its full budget.
        n_iters = config.root_warm_n_iters
    remaining_cap = _remaining_cap()
    if remaining_cap is not None and remaining_cap <= 0.0:
        raise TimeoutError("BaB dual batch time cap exhausted before solving")
    max_time = dual_config.max_time
    if remaining_cap is not None:
        max_time = (
            remaining_cap
            if dual_config.max_time <= 0.0
            else min(dual_config.max_time, remaining_cap)
        )
    capped_dual_config = replace(
        dual_config,
        max_time=max_time,
        n_iters=n_iters,
    )
    memory_enabled = batched_bounds.lb.device.type == "cuda" and config.frontier_mem_safety > 0
    if memory_enabled:
        capped_dual_config = limit_alpha_layout(
            net, assert_layer, batched_bounds, k_actual, keep_rows, capped_dual_config,
        )
    result = solver.solve_spec_batch(
        net,
        bounds_dict,
        out_spec,
        optimize=optimize,
        dual_config=capped_dual_config,
        recover_witness=config.recover_witness,
        fixed_slopes=fixed_slopes,
        screen_rows=config.screen_rows and not is_child_batch,
        replay_screen=config.substitute and config.interval_root,
        input_shape=tuple(batched_bounds.lb.shape[1:]),
        keep_rows=keep_rows,
        split_signs=batch.split_signs if eta_enabled else None,
        eta=batch.incremental_eta if eta_enabled else None,
        incremental_alphas=(
            batch.incremental_alpha
            if dual_config.incremental_start_enabled
            else None
        ),
        incremental_etas=(
            batch.incremental_eta
            if eta_enabled and dual_config.incremental_start_enabled
            else None
        ),
        optimize_alpha=not (
            config.eta_only_children and is_child_batch
        ),
        refresh_forward=root_bounds_dict is None,
        # A terminal root screen never branches or ranks child domains.
        return_nu=_neuron_branching_supported(config) and not (
            config.root_screen_only and not config.presplit_levels
        ),
        reuse_bounds_for_branching=root_bounds_dict is not None,
        forward_frame=forward_frame,
        relations=relations,
        incremental_lambda=(
            batch.incremental_lambda
            if relations is not None and dual_config.incremental_start_enabled
            else None
        ),
    )
    if climb_metrics is not None:
        climb_metrics.adam_iterations += solver.last_alpha_iterations
        climb_metrics.nu_pass_rows += solver.last_nu_pass_rows
    result = replace(result, base_reference_bounds=base_reference_bounds)
    if optimize:
        result = save_warm_state(
            batch, result, eta_enabled=eta_enabled, relations=relations,
            memory_planner=memory_planner, memory_enabled=memory_enabled, k_actual=k_actual,
            per_class_alpha=capped_dual_config.per_class_alpha, retain_root_alpha=retain_root_alpha,
        )
    return result


def _root_oom_guard(function: Callable[..., VerifyResult]) -> Callable[..., VerifyResult]:
    """Root setup has no committed frontier yet; OOM cannot prove its domain."""
    @wraps(function)
    def guarded(*args: Any, **kwargs: Any) -> VerifyResult:
        """Translate only allocator OOM, leaving all other errors visible."""
        try:
            return function(*args, **kwargs)
        except RuntimeError as error:
            # A shared GPU can also fail inside cuBLAS, which reports a plain RuntimeError.
            if not isinstance(error, torch.cuda.OutOfMemoryError) and "CUBLAS_STATUS_ALLOC_FAILED" not in str(error):
                raise
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                "reason": "root_out_of_memory", "nodes": 0, "iterations": 0,
                "pool_remaining": 1, "oom_failures": 1,
                "any_dropped_frontier_memory": False,
            })
    return guarded


def _kernel_policy(function: Callable[..., VerifyResult]) -> Callable[..., VerifyResult]:
    """Run every bound pass of one BaB call under its DualConfig kernel policy."""
    @wraps(function)
    def with_policy(*args: Any, **kwargs: Any) -> VerifyResult:
        dual_config = kwargs.get("dual_config")
        with fast_kernels(
            dual_config is not None and dual_config.fast_kernels,
            interval_conv=dual_config is not None and dual_config.interval_conv,
        ):
            return function(*args, **kwargs)
    return with_policy


class BoundObserver(Protocol):
    """Receives the bounds behind each trace row of verify_bab_batched (they are read to the host)."""

    def root(self, lower_bounds: torch.Tensor) -> None:
        """Lower bounds of the first dual solve: the root presolve, or the first wave without one."""

    def wave(
        self, popped: Optional[torch.Tensor], evaluated: Optional[torch.Tensor],
        effective: Optional[torch.Tensor], proved: Optional[List[bool]],
        frontier_lower_bound: Optional[float],
    ) -> None:
        """Called as each trace row is built.

        For a bounded wave, per lane: the bound stored on the popped row, the bound of this
        solve, the effective bound (at least the parent's) and whether the solve proved the
        lane; all None for a row without a committed bound. ``frontier_lower_bound`` is the
        lowest bound of the open rows at that point, None when no row is open.
        """


@_kernel_policy
@_root_oom_guard
@torch.no_grad()
def verify_bab_batched(
    net: Net,
    solver_factory: Callable[[], Solver],
    config: Optional[BaBConfig] = None,
    *,
    max_batch_size: Union[int, str],
    time_budget_s: Optional[float] = None,
    dual_config: Optional[DualConfig] = None,
    trace: Optional[List[Dict[str, Any]]] = None,
    bound_observer: Optional[BoundObserver] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    candidate_check: Callable[[torch.Tensor], bool] | None = None,
) -> VerifyResult:
    """[BATCHED-API] K-batched Branch-and-Bound verification (single instance).

    Per iteration::

        K       = min(len(pool), max_batch_size, max_nodes - processed)
        batch   = pool.pop(K)                       # [K, D_flat]
        sol     = setup_and_solve_batch(net, [K,*input_shape] bounds, solver_factory())
        # decode per-lane:
        #   UNSAT       -> prune (region certified)
        #   SAT + validated counterexample -> FALSIFIED (terminate)
        #   SAT spurious / UNKNOWN -> branch (or drop at max_depth)

    Soundness: returns CERTIFIED only when the pool drains via UNSAT pruning
    with every processed sub-box resolved (``all_resolved_unsat`` and
    ``pool.empty``). If the time/node budget exhausts with unproven sub-boxes
    remaining (branched-then-never-revisited, or dropped at ``max_depth``),
    returns UNKNOWN with
    ``metadata['reason'] == 'budget_exhausted_with_unproven_subboxes'``.

    Args:
        net: ACT network with a single-instance INPUT_SPEC (B=1 seed).
        solver_factory: callable returning a fresh ``Solver`` per iteration
            (no state leakage across iterations).
        config: ``BaBConfig``; ``max_depth`` and ``max_nodes`` cap the search
            tree.
        max_batch_size: required cap on K, an int >= 1 or ``"auto"`` (sizes K
            from GPU memory; ``config.auto_batch_cap`` on CPU). There is no
            implicit default: callers pass the central
            ``BackendConfig.bab_max_batch_size`` or an explicit value.
        time_budget_s: wall-clock budget (default 100 s).
        trace: if a list is supplied, one dict per iteration is appended with
            keys iter, K, pool_before, pool_after, pruned_unsat, branched,
            falsified_lane, max_depth, spec_rows_kept, elapsed_s.
        bound_observer: optional :class:`BoundObserver` given the root bounds and,
            with every trace row, the bounds of its wave (needs ``trace``; reads
            those bounds to the host).
        candidate_check: additional filter for sign and phase proposals before
            ending root search. Rejection never prunes a domain.
        on_progress: optional observer called after each committed wave and on
            termination with JSON-friendly search state.
    """
    run_started = _monotonic()
    if config is None:
        config = BaBConfig()
    # Fields may have been changed since construction: refuse unsound combinations here too.
    config.validate()
    progress_emitter = BaBProgressEmitter(on_progress) if (on_progress is not None or _gui.enabled) else None
    budget_s = time_budget_s if time_budget_s is not None else 100.0
    if not math.isfinite(budget_s) or budget_s < 0:
        raise ValueError(
            f"time_budget_s must be finite and non-negative, got {budget_s}"
        )
    presolve_budget_s = (
        config.presolve_time_fraction * budget_s
        if config.presolve_time_fraction > 0.0
        else budget_s
    )

    budget = SearchBudget(_monotonic, run_started, budget_s, presolve_budget_s)
    assert_layer = get_assert_layer(net)
    if dual_config is None:
        dual_config = DualConfig()
    climb = ClimbSession.from_config(
        config, net, cast(str, assert_layer.params["kind"]), dual_config
    )
    auto_batch = isinstance(max_batch_size, str) and max_batch_size == "auto"
    if auto_batch:
        effective_batch = int(config.auto_batch_cap)
    else:
        effective_batch = int(max_batch_size)
    if effective_batch < 1:
        raise ValueError(f"max_batch_size must be >= 1, got {effective_batch}")

    search = _Search(
        net, solver_factory, config, dual_config, assert_layer, budget,
        auto_batch, trace, bound_observer, progress_emitter, climb, candidate_check=candidate_check,
    )
    result = search.initialize(effective_batch)
    if result is not None:
        return result
    return search.run()


@dataclass
class _Search:
    """Own one query. Per-wave tensor temporaries live on the solve stack."""

    net: Net
    solver_factory: Callable[[], Solver]
    config: BaBConfig
    dual_config: DualConfig
    assert_layer: Layer
    budget: SearchBudget
    auto_batch: bool
    trace: list[dict[str, Any]] | None
    bound_observer: BoundObserver | None
    progress_emitter: BaBProgressEmitter | None
    climb: ClimbSession | None
    candidate_check: Callable[[torch.Tensor], bool] | None = None

    def _configure_branching(self) -> None:
        config, climb = self.config, self.climb
        # "fsb" keeps its original per-candidate dual probes; the batched filtered probe is "kfsb"
        # (kfsb_candidates=3, kfsb_reduceop="min" probes the way a batched "fsb" would).
        probe_policy = None
        fsb_dual_solver = None
        match config.branching_method:
            case "fsb":
                fsb_dual_solver = DualSolver()
            case "kfsb":
                probe_policy = ProbePolicy(config.kfsb_candidates, config.kfsb_reduceop,
                                           top2=config.kfsb_top2, compact=config.kfsb_compact,
                                           learn=config.climb_probes)
        # "gain" measures child bounds directly; its fallback (when no measured
        # decision is available) is BaBSR — it reuses the dual ν scores and
        # degrades to width-based only when ν/bounds are absent, which is strictly
        # better than a random fallback.
        brancher_method = (
            "babsr" if probe_policy is not None or config.branching_method == "gain"
            else config.branching_method
        )
        self.brancher: BranchingStrategy = _build_branching_strategy(
            brancher_method, dual_solver=fsb_dual_solver, neuron_only=climb is not None
        )

        self.multi_split_stats: Dict[str, int] = {
            "multi_split_k_requested": int(config.multi_split_levels),
            "multi_split_k_used": 1,
            "multi_split_wave_count": 0,
            "multi_split_clamped_wave_count": 0,
            "multi_split_lane_starved_count": 0,
        }
        self.probe_policy = probe_policy
        self.probes = dict(probe_proofs=0, probe_pruned=0, probe_forced=0)
        self.wave_index = 0
        self.llm_probe = None

    def _create_pool(self) -> tuple[BoundingStrategy, bool]:
        """Validate the chosen queue before it can receive provenance-bearing rows."""
        config, climb, progress_emitter = self.config, self.climb, self.progress_emitter
        pool = _build_bounding(
            config.bounding,
            depth_weight=config.bounding_depth_weight,
            bound_weight=config.bounding_bound_weight,
            cooling_rate=config.sa_cooling_rate,
            mcts_exploration=config.mcts_exploration,
            mcts_lambda=config.mcts_lambda,
            mcts_virtual_loss=config.mcts_virtual_loss,
            top_k=config.top_k,
        )
        if config.llm_probe_enabled:
            from act.pipeline.verification import llm_probe as _llm
            self.llm_probe = _llm.build_llm_probe(config)

        # Progress events need stable IDs even when the configured search does not.
        provenance = (
            progress_emitter is not None
            or config.provenance_enabled
            or (climb is not None and config.climb_merge_enabled)
            or isinstance(pool, MCTSBounding)
        )
        if provenance and not isinstance(pool, (RandomBounding, TopKBounding, MCTSBounding)):
            raise ValueError(
                "provenance_enabled requires a bounding that preserves node_id/parent_id, "
                f"not '{config.bounding}'"
            )
        if isinstance(pool, MCTSBounding) and config.presplit_levels > 0:
            raise ValueError(
                "bounding='mcts' is incompatible with presplit_levels>0: the "
                "pre-split root batch carries no node_id/parent_id provenance"
            )
        return pool, provenance

    def _create_slab(
        self, prepared: PreparedRoot, climb_pool: TopKBounding | None,
        planner: FrontierMemoryPlanner, provenance: bool, effective_batch: int,
    ) -> SlabTopKBounding | None:
        """Use packed storage only when every initial lane fits the capacity."""
        config, dual_config, climb = self.config, self.dual_config, self.climb
        assert_layer, root_batch = self.assert_layer, prepared.batch
        spec_keep_rows, relations = prepared.spec_keep_rows, prepared.relations
        node_root_fwd = prepared.node_root_fwd
        if config.climb_tensor_frontier:
            assert node_root_fwd is not None and climb is not None and climb_pool is not None
            column_plan = ColumnPlan.build(climb.codec, node_root_fwd)
            specs = int(spec_keep_rows.numel()) if spec_keep_rows is not None else int(assert_layer.params["M"])
            max_split = max(1, config.multi_split_levels, config.ramp_split_levels)
            slab_shape = FrontierShape(
                min(config.max_depth + max_split + config.presplit_levels, column_plan.padded_width),
                specs, specs if dual_config.per_class_alpha else 1, provenance,
                relations.count if relations is not None else 0,
                stamps=config.climb_merge_guard == "revision",
            )
            root_rows = len(root_batch)
            # Free slots are stored as signed 32-bit indices.
            search_limit = min(2**31, root_rows + config.max_nodes * (2**max_split - 1))
            capacity = planner.slab_capacity(
                slab_shape.row_bytes(column_plan),
                min(search_limit, max(root_rows, 4 * effective_batch)),
            )
            if capacity >= root_rows:
                return SlabTopKBounding(
                    climb_pool, TensorFrontier(column_plan, root_batch, slab_shape, capacity),
                    planner, search_limit=search_limit, revision=lambda: climb.library.revision,
                )
        return None

    def initialize(self, effective_batch: int) -> VerifyResult | None:
        """Build and screen the uncommitted root before allocating the frontier."""
        net, config, dual_config = self.net, self.config, self.dual_config
        assert_layer, climb, auto_batch = self.assert_layer, self.climb, self.auto_batch
        progress_emitter, bound_observer = self.progress_emitter, self.bound_observer
        self._configure_branching()
        terminal_stats: Dict[str, Any] = {
            "terminal_lp_calls": 0,
            "terminal_lp_lanes": 0,
            "terminal_lp_certified": 0,
            "terminal_input_fallback_lanes": 0,
            "terminal_retired_lanes": 0,
            "terminal_failure_reasons": {},
        } if config.terminal_lp_enabled else {}

        policy = ChildPolicy(config.child_policy)
        row_climb = None
        if config.climb_by_row:
            from act.back_end.bab.row_climb import RowClimb
            row_climb = RowClimb(config, net, assert_layer.params["kind"], dual_config)
        profile = dict(bound_s=0., branch_s=0., core_s=0., bounded=0, pruned=0, history=[])

        pool, provenance = self._create_pool()
        frontier_cap = int(config.frontier_cap)

        root_bounds = seed_from_input_specs(gather_input_spec_layers(net))
        climb_pool = cast(TopKBounding, pool) if climb is not None else None
        copies = FrontierCopies() if climb_pool is not None else None
        syncs = (
            CudaWaveSyncs()
            if climb is not None and config.climb_profile_syncs and root_bounds.lb.device.type == "cuda"
            else None
        )
        if climb_pool is not None:
            climb_pool.climb_copies = copies

        self.copies, self.syncs = copies, syncs
        self.initial_copy_bytes = 0
        planner = FrontierMemoryPlanner(
            root_bounds.lb.device, config.frontier_mem_safety, config.frontier_offload,
            4 * max(1, _net_bound_elements(net)) * 256, config.frontier_lane_window,
        )
        planner.calibrate_initial_lane(pool)
        if auto_batch and root_bounds.lb.device.type == "cuda":
            effective_batch = auto_initial_batch(
                _net_bound_elements(net), config,
                planner.snapshot(pool).available if planner.active else None,
            )
        batch_policy = (
            replace(
                config, auto_batch_cap=config.auto_batch_cap if auto_batch else effective_batch,
                auto_batch_floor=config.auto_batch_floor if auto_batch else 1,
            ) if planner.active else config
        )
        if root_bounds.lb.shape[0] != 1:
            raise ValueError("verify_bab_batched requires one root sample; slice the net before BaB")
        input_shape: tuple[int, ...] = tuple(root_bounds.lb.shape[1:])

        per_lane_dim = int(root_bounds.lb[0].numel())
        input_ids = net.by_id[find_entry_layer_id(net)].out_vars
        n_input_vars = len(input_ids)
        if n_input_vars != per_lane_dim:
            raise ValueError(
                f"verify_bab_batched: INPUT layer declares {n_input_vars} variables "
                f"but the per-lane input dim is {per_lane_dim}. The net was likely "
                f"converted with a batched input shape (B baked into INPUT vars); "
                f"synthesize per-instance (B=1) models before BaB."
            )

        prepared = RootPresolver(
            net=net, assert_layer=assert_layer, root_bounds=root_bounds,
            config=config, dual_config=dual_config, budget=self.budget,
            climb=climb, row_climb=row_climb, policy=policy, profile=profile,
            progress_emitter=progress_emitter,
            report_root=bound_observer.root if bound_observer is not None else None,
            storage_metadata=self._climb_storage_metadata, solve_dual=_solve_dual_batch,
            forward_bounds=compute_forward_bounds, candidate_check=self.candidate_check,
        ).prepare(provenance=provenance, neuron_splits=_neuron_branching_supported(config))
        if isinstance(prepared, VerifyResult):
            return prepared
        root_batch = prepared.batch
        slab_pool = self._create_slab(prepared, climb_pool, planner, provenance, effective_batch)
        if slab_pool is not None:
            pool = climb_pool = slab_pool
        wave_blocks = (
            WaveBlocks(config.climb_wave_blocks, config.climb_wave_overlap, root_bounds.lb.device)
            if climb is not None and config.climb_wave_blocks > 1 else None
        )
        pool.push(planner.prepare_push(pool, root_batch, allow_evict=True))
        if copies is not None and climb_pool is not None:
            self.initial_copy_bytes = copies.copied
            climb_pool.observe_climb_storage()
        self.frontier = SearchFrontier(
            pool=pool, planner=planner, slab_pool=slab_pool, wave_blocks=wave_blocks,
            climb=climb, progress_emitter=progress_emitter, provenance=provenance,
            frontier_cap=frontier_cap, batch_policy=batch_policy,
            effective_batch=effective_batch, processed=prepared.substitution_nodes,
            node_counter=prepared.node_counter, terminal_stats=terminal_stats,
        )
        self.frontier.enforce_cap(report_eviction=False)
        self.root_bounds = root_bounds
        self.input_ids = input_ids
        self.climb_pool, self.row_climb = climb_pool, row_climb
        self.profile, self.root_reported = profile, prepared.root_reported
        self.bounder = WaveBounder(
            net=net, assert_layer=assert_layer, config=config, dual_config=dual_config,
            budget=self.budget, solver_factory=self.solver_factory, solve_dual=_solve_dual_batch,
            input_shape=input_shape, policy=policy, climb=climb, spec_keep_rows=prepared.spec_keep_rows,
            node_root_fwd=prepared.node_root_fwd, presolve=prepared.presolve,
            phase_cuts=prepared.phase_cuts, relations=prepared.relations, profile=profile,
        )
        self.substitution_nodes, self.cut_stats = prepared.substitution_nodes, prepared.cut_stats
        self.terminal_lane_bases: dict[tuple[bytes, bytes], Any] = {}
        self.branch_plan = BranchPlan(
            net=net, config=config, dual_config=dual_config, assert_layer=assert_layer,
            budget=self.budget, brancher=self.brancher, probe_policy=self.probe_policy,
            solve_dual=_solve_dual_batch, relu_candidates=lanes_with_relu_candidates,
            multi_split_stats=self.multi_split_stats, probes=self.probes, llm_probe=self.llm_probe,
            ramp_split_active=any(layer.kind == LayerKind.CONV2D.value for layer in net.layers),
        )
        return None

    def _climb_storage_metadata(self) -> dict[str, Any]:
        copies, syncs = self.copies, self.syncs
        assert copies is not None
        return {
            "climb_pool_bytes_copied": copies.copied - self.initial_copy_bytes,
            "climb_bytes_per_row_by_field": dict(copies.peak_by_field),
            "climb_host_syncs": syncs.total_current if syncs is not None else 0,
        }

    def _branching_metadata(self) -> dict[str, Any]:
        config, climb, run = self.config, self.climb, self.frontier
        retired = run.retired
        _assert_multi_split_invariants(self.multi_split_stats)
        meta: dict[str, Any] = dict(self.multi_split_stats)
        meta.update(run.terminal_stats)
        if config.profile_search:
            meta["search_profile"] = self.profile
        if config.substitute:
            meta["substitution_nodes"] = self.substitution_nodes
            meta.update(self.cut_stats)
        if config.child_policy != "full":
            meta["child_lanes"] = self.bounder.policy.lanes
        if config.climb_probes:
            meta.update(self.probes)
        if self.row_climb is not None:
            meta.update(self.row_climb.metadata())
        if config.multi_dual:
            meta["multi_dual_rows"] = self.bounder.relations.count if self.bounder.relations else 0
        if self.bounder.phase_cuts is not None:
            meta.update(self.bounder.phase_cuts.metadata())
        meta.update(run.planner.metadata())
        if run.slab_pool is not None:
            meta.update(run.slab_pool.slab_metadata())
        meta.update(
            any_dropped_max_depth=retired.any_dropped_max_depth,
            dropped_max_depth_nodes=retired.dropped_max_depth_nodes,
            unsplittable_inputs=retired.unsplittable_inputs,
            dropped_frontier_cap_nodes=run.dropped_frontier_cap_nodes,
            any_retired_no_relu_candidate=retired.any_retired_no_relu_candidate,
            any_retired_terminal=retired.any_retired_terminal,
        )
        meta["bounding_top_k_effective"] = int(getattr(run.pool, "k", 0))
        meta["max_wave_lanes"] = run.max_k_seen
        if _witness_residual_branching_active(config):
            meta["witness_residual_fallback_count"] = int(getattr(self.brancher, "fallback_count", 0))
            meta["witness_residual_diff_from_babsr_count"] = int(
                getattr(self.brancher, "different_from_babsr_count", 0)
            )
        if climb is not None:
            meta.update(climb.metadata())
            meta.update(self._climb_storage_metadata())
        return meta

    def _trace(self, wave: WaveTransaction, bounded: _BoundWave | None = None,
               *, lane: int | None = None, k: int | None = None) -> None:
        """Append exactly one record and pair observer data with its committed solve."""
        if self.trace is None:
            return
        pool, iteration = self.frontier.pool, self.frontier.iteration
        spec_keep_rows = self.bounder.spec_keep_rows
        climb, climb_pool, copies, syncs = self.climb, self.climb_pool, self.copies, self.syncs
        bound_observer = self.bound_observer
        row: dict[str, Any] = {
            "iter": iteration,
            "K": wave.k_actual if k is None else k,
            "pool_before": wave.pool_before,
            "pool_after": len(pool),
            "pruned_unsat": bounded.pruned if bounded is not None else 0,
            "branched": bounded.branched if bounded is not None else 0,
            "falsified_lane": lane,
            "max_depth": wave.batch_max_depth,
            "spec_rows_kept": (
                int(spec_keep_rows.numel()) if spec_keep_rows is not None else None
            ),
            "elapsed_s": self.budget.elapsed(),
        }
        if climb is not None and copies is not None and climb_pool is not None:
            row.update({
                key: value - wave.pass_start[key]
                for key, value in climb.metrics.pass_counts().items()
            })
            row.update(
                climb_pool_bytes_copied=copies.copied - wave.copy_start,
                climb_bytes_per_row_by_field=dict(copies.wave_by_field),
                climb_host_syncs=syncs.wave if syncs is not None else 0,
            )
            if syncs is not None:
                syncs.trace_row = row
        if bound_observer is not None:
            frontier_lb = pool.frontier_lower_bound()
            if bounded is not None:
                original_batch, dual = wave.original_batch, bounded.dual
                assert original_batch is not None and dual is not None
                if not self.root_reported:
                    bound_observer.root(dual.lower_bounds)
                    self.root_reported = True
                bound_observer.wave(
                    original_batch.lower_bound, dual.lower_bounds, bounded.lower_bound,
                    [status == SolveStatus.UNSAT for status in bounded.solution.statuses], frontier_lb,
                )
            else:
                bound_observer.wave(None, None, None, None, frontier_lb)
        self.trace.append(row)

    def _enqueue(self, wave: WaveTransaction, split: SplitChildren) -> None:
        """Apply row-local cores before minting provenance for surviving children."""
        if self.row_climb is not None and self.config.climb_lift_rows and split.phases is None:
            start_core = self.budget.now()
            split.children, split.parent_index = self.row_climb.before_push(
                split.children, split.parent_index,
            )
            if self.config.profile_search:
                self.profile["core_s"] += self.budget.now() - start_core
            if not len(split.parent_index):
                return
        wave.enqueue(split)

    def _falsified(self, wave: WaveTransaction, bound: _BoundWave, lane: int,
                   witness: torch.Tensor, *, terminal: bool = False) -> VerifyResult:
        """Emit the original lane ID and preserve the terminal LP source when present."""
        batch, run = bound.batch, wave.run
        self._trace(wave, bound, lane=lane)
        if self.progress_emitter is not None:
            self.progress_emitter.finish_terminal(
                wave=run.iteration, status=VerifyStatus.FALSIFIED.name,
                reason="terminal_lp" if terminal else "counterexample", frontier_size=len(run.pool),
                node_id=int(batch.node_id[lane]) if batch.node_id is not None else None,
                parent_id=int(batch.parent_id[lane]) if batch.parent_id is not None else None,
                depth=int(batch.depths[lane]),
            )
        return VerifyResult(
            VerifyStatus.FALSIFIED,
            counterexample=witness.detach().cpu().clone(),
            metadata={
                "nodes": run.processed + wave.k_actual, "iterations": run.iteration,
                "lane": lane, "K": wave.k_actual, "nodes_minted": run.node_counter,
                **({"resolved_by": "terminal_lp"} if terminal else {}),
                "any_dropped_frontier_cap": run.any_dropped_frontier_cap,
                **self._branching_metadata(),
            },
        )

    def _witness(self, wave: WaveTransaction, bound: _BoundWave) -> VerifyResult | None:
        """Validate solver candidates on the concrete network before branching."""
        solution, net, input_ids = bound.solution, self.net, self.input_ids
        input_shape = self.bounder.input_shape
        sat_lane_idx = [
            i for i, s in enumerate(solution.statuses) if s == SolveStatus.SAT
        ]
        if sat_lane_idx:
            input_index = _variable_index(input_ids, solution.x.device)
            sat_idx_t = torch.tensor(
                sat_lane_idx, device=solution.x.device, dtype=torch.long,
            )
            # Select lanes and input coordinates together. The intermediate
            # variables can be hundreds of times wider than the inputs.
            x_input_flat = solution.x[sat_idx_t[:, None], input_index[None, :]]
            x_input_shaped = (
                x_input_flat.reshape(len(sat_lane_idx), *input_shape)
                if input_shape
                else x_input_flat
            )
            violations = validate_counterexamples(net, x_input_shaped).tolist()
            for j, lane in enumerate(sat_lane_idx):
                if violations[j]:
                    return self._falsified(wave, bound, lane, x_input_shaped[j])
        return None

    def _learn(self, wave: WaveTransaction, bound: _BoundWave) -> torch.Tensor:
        """Charge complement solves immediately, including if the main wave retries."""
        config, climb, row_climb = self.config, self.climb, self.row_climb
        batch, solution, dual_solve_result = bound.batch, bound.solution, bound.dual
        k_actual, run = wave.k_actual, wave.run
        unresolved_idx = torch.tensor(
            [i for i, status in enumerate(solution.statuses) if status != SolveStatus.UNSAT],
            device=batch.lb.device,
            dtype=torch.long,
        )
        if climb is not None:
            assert dual_solve_result is not None
            climb.learn(batch, solution.statuses, dual_solve_result, k_actual)
            run.processed += climb.bound_complements(
                self.bounder.complement,
                self.budget.remaining, min(run.effective_batch, config.max_nodes - run.processed - k_actual),
            )

        if row_climb is not None and dual_solve_result is not None and self.budget.remaining() > 0:
            core_start = _monotonic()
            row_climb.learn(batch, dual_solve_result)
            if config.profile_search:
                self.profile["core_s"] += _monotonic() - core_start
        return unresolved_idx

    def _terminal(
        self, wave: WaveTransaction, bound: _BoundWave,
        unresolved: SubproblemBatch, unresolved_idx: torch.Tensor,
    ) -> tuple[SubproblemBatch, torch.Tensor] | VerifyResult:
        """Retire a terminal lane only with a certificate, a witness or a proof veto."""
        from act.back_end.solver.solver_torchlp import solve_terminal_batch

        config, net, climb = self.config, self.net, self.climb
        progress_emitter = self.progress_emitter
        terminal_stats, terminal_lane_bases = wave.run.terminal_stats, self.terminal_lane_bases
        batch, k_actual = bound.batch, wave.k_actual
        bounds_dict_for_branching, nu_per_layer_for_branching = bound.bounds, bound.sensitivities
        terminal_bounds, terminal_nu = slice_branching_state(
            bounds_dict_for_branching, nu_per_layer_for_branching,
            unresolved_idx, k_actual,
        )
        has_candidate = lanes_with_relu_candidates(
            unresolved, terminal_bounds, terminal_nu,
        )
        terminal_rows = torch.where(~has_candidate)[0]
        if terminal_rows.numel():
            terminal_batch = unresolved.select(terminal_rows)
            terminal_count = terminal_batch.batch_size
            terminal_result = solve_terminal_batch(
                net, self.bounder.inputs(terminal_batch),
                terminal_batch.split_signs, deadline=self.budget.deadline,
                reference_bounds=(
                    None if terminal_bounds is None
                    else slice_bounds_dict(terminal_bounds, terminal_rows)
                ),
                lane_bases=terminal_lane_bases,
            )
            terminal_stats["terminal_lp_calls"] += 1
            terminal_stats["terminal_lp_lanes"] += terminal_count
            proved = torch.tensor(
                [terminal_result.has_lp_certificate(i) for i in range(terminal_count)],
                device=batch.lb.device, dtype=torch.bool,
            )
            certified = int(proved.sum())
            bound.pruned += certified
            terminal_stats["terminal_lp_certified"] += certified
            if progress_emitter is not None and certified:
                progress_emitter.mark_outcome(
                    terminal_batch.select(torch.where(proved)[0]), "proved_terminal",
                )
            for local, status in enumerate(terminal_result.statuses):
                if status == VerifyStatus.FALSIFIED:
                    lane = int(unresolved_idx[terminal_rows[local]])
                    return self._falsified(
                        wave, bound, lane, terminal_result.witnesses[local], terminal=True,
                    )
            if climb is not None and certified:
                climb.learn_terminal(
                    terminal_batch.select(torch.where(proved)[0]),
                    deadline=self.budget.deadline,
                )
            splittable, axes = _terminal_input_axes(terminal_batch)
            fallback = (~proved & splittable
                        & (terminal_batch.depths < int(config.max_depth)))
            if self.budget.remaining() <= 0:
                fallback.fill_(False)
            fallback_rows = torch.where(fallback)[0]
            if fallback_rows.numel():
                fallback_batch = terminal_batch.select(fallback_rows)
                fallback_children, fallback_parents = split_input(
                    fallback_batch, axes.index_select(0, fallback_rows),
                )
                self._enqueue(wave, SplitChildren(fallback_batch, fallback_children, fallback_parents))
                bound.branched += fallback_batch.batch_size
                terminal_stats["terminal_input_fallback_lanes"] += fallback_batch.batch_size
            for local in torch.where(~proved & ~fallback)[0].tolist():
                if progress_emitter is not None:
                    progress_emitter.mark_outcome(
                        terminal_batch.select(torch.tensor([local], device=terminal_batch.lb.device)),
                        "retired_terminal",
                    )
                wave.run.retired.any_retired_terminal = True
                terminal_stats["terminal_retired_lanes"] += 1
                failure = terminal_result.reasons[local] or "unproved_terminal"
                if self.budget.remaining() <= 0:
                    failure += ":deadline_exhausted"
                elif terminal_batch.depths[local] >= int(config.max_depth):
                    failure += ":max_depth"
                elif not bool(splittable[local]):
                    failure += ":input_unsplittable"
                failures = terminal_stats["terminal_failure_reasons"]
                failures[failure] = failures.get(failure, 0) + 1
                if climb is not None:
                    climb.retire_lanes_without_relu_candidate(1)
            keep = torch.where(has_candidate)[0]
            unresolved = unresolved.select(keep)
            unresolved_idx = unresolved_idx.index_select(0, keep)
        return unresolved, unresolved_idx

    def _branch(self, wave: WaveTransaction, bound: _BoundWave, unresolved_idx: torch.Tensor,
                policy: Any, remaining_nodes: int, elapsed: float) -> VerifyResult | None:
        """Keep a lane-to-solve index through row restrictions and terminal LPs."""
        config, run = self.config, wave.run
        batch, node_lower_bound = bound.batch, bound.lower_bound
        row_climb, profile = self.row_climb, self.profile
        unresolved = batch.select(unresolved_idx)
        unresolved.lower_bound = node_lower_bound.index_select(
            0, unresolved_idx.to(node_lower_bound.device)
        )
        if row_climb is not None and bound.dual is not None:
            core_start = _monotonic()
            unresolved, kept = row_climb.restrict(unresolved)
            unresolved_idx = unresolved_idx.index_select(0, kept)
            if config.profile_search:
                profile["core_s"] += _monotonic() - core_start
        if self.climb is not None:
            unresolved, kept_rows = wave.restrict(unresolved)
            unresolved_idx = unresolved_idx.index_select(0, kept_rows)
        if config.terminal_lp_enabled and unresolved.batch_size:
            outcome = self._terminal(wave, bound, unresolved, unresolved_idx)
            if isinstance(outcome, VerifyResult):
                return outcome
            unresolved, unresolved_idx = outcome

        branch = BranchWave(
            plan=self.branch_plan, run=run, profile=self.profile, input_shape=self.bounder.input_shape,
            spec_keep_rows=self.bounder.spec_keep_rows, node_root_fwd=self.bounder.node_root_fwd,
            dual_solve_result=bound.dual, wave_policy=policy, wave_index=self.wave_index,
            remaining_nodes=remaining_nodes, elapsed=elapsed,
        )
        split = branch.split(
            unresolved, unresolved_idx, wave.k_actual, bound.bounds, bound.sensitivities, bound.witness,
        )
        self.split_used = branch.split_used
        if split is not None:
            bound.branched += split.parents.batch_size
            self._enqueue(wave, split)
        return None

    def _finish(self, wave: WaveTransaction, bound: _BoundWave, policy: Any, started: float) -> None:
        """Observe and recalibrate only after a successful frontier commit."""
        run, config = wave.run, self.config
        pool, planner, iteration, k_actual = run.pool, run.planner, run.iteration, wave.k_actual
        batch, solution, node_lower_bound = bound.batch, bound.solution, bound.lower_bound
        profile, stage, bounds_dict_for_branching = self.profile, bound.stage, bound.bounds
        if config.profile_search and (iteration <= 5 or iteration % 25 == 0):
            profile["history"].append(dict(wave=iteration, elapsed_s=self.budget.elapsed(), frontier=len(pool),
                                           frontier_lb=pool.frontier_lower_bound(),
                                           wave_lb=float(node_lower_bound.min()), stage=stage))
        if isinstance(pool, MCTSBounding):
            # Only a committed, concretely checked wave earns a visit/reward.
            assert batch.node_id is not None
            n_unstable = max(1, sum(
                int(((b.lb < 0) & (b.ub > 0)).sum().item())
                for b in (bounds_dict_for_branching or {}).values()
            ) // k_actual)
            pool.observe(
                batch.node_id, node_lower_bound, solution.statuses,
                batch.depths, n_unstable,
            )
        self._trace(wave, bound)
        if self.progress_emitter is not None:
            self.progress_emitter.finish_wave(
                iteration, batch, solution, node_lower_bound,
                bound.dual.reference_bounds if bound.dual is not None else None,
                config.solver_tier, len(pool), pool.node_ids(),
            )

        if isinstance(pool, MCTSBounding):
            log.info(
                "mcts: nodes=%d n_tot=%d frontier N[parent] histogram=%s",
                run.processed,
                pool.n_tot,
                pool.frontier_parent_visit_histogram(),
            )

        planner.end_bound(bound.start_bytes, k_actual)
        if (self.auto_batch or planner.active) and self.root_bounds.lb.device.type == "cuda":
            run.max_k_seen = max(run.max_k_seen, k_actual)
            run.effective_batch = auto_recalibrate_batch(
                (planner.lane_bytes * run.max_k_seen if planner.active
                 else torch.cuda.max_memory_allocated(self.root_bounds.lb.device)),
                run.max_k_seen, run.batch_policy,
                budget_bytes=(planner.snapshot(pool).available if planner.active else None),
            )

        if self.llm_probe is not None:
            from act.pipeline.verification import llm_probe
            self.llm_probe.end_wave(llm_probe.WaveOutcome(
                wave_index=self.wave_index,
                pool_before=wave.pool_before,
                pool_after=len(pool),
                k_requested_used=k_actual,
                split_k_used=self.split_used if self.split_used is not None else 1,
                refine_iters_used=policy.refine_iters if policy is not None and policy.refine_iters is not None else 0,
                certified_count=0,
                falsified_found=False,
                branched_count=0,
                best_lb_before=None,
                best_lb_after=None,
                wave_time_s=time.time() - started,
                fallback_used=False,
            ))
            self.wave_index += 1

    def _wave(self, wave: WaveTransaction, elapsed: float) -> bool | VerifyResult:
        """Run one bounded attempt. True continues the search, False stops with open work."""
        run, config, climb = wave.run, self.config, self.climb
        pool, wave_blocks, slab_pool = run.pool, run.wave_blocks, run.slab_pool
        next_block = wave_blocks is not None and wave_blocks.pending
        if next_block:
            # Only Lift runs between blocks. Fold and Merge wait for the next wave.
            assert wave_blocks is not None and climb is not None
            wave.original_batch = wave_blocks.next(climb, slab_pool.slab if slab_pool is not None else None)
            if not len(wave.original_batch):
                return True
        elif climb is not None:
            wave.in_prepop_climb = True
            climb.before_pop(cast(TopKBounding, pool))
            self.bounder.node_root_fwd = climb.fold(cast(TopKBounding, pool), self.bounder.node_root_fwd)
            wave.in_prepop_climb = False
        if pool.empty and not next_block:
            return False

        remaining_nodes = config.max_nodes - run.processed
        wave.k_requested = len(wave.original_batch) if wave.original_batch is not None else min(
            len(pool), run.effective_batch, remaining_nodes,
        )
        if wave.k_requested <= 0:
            return False

        run.iteration += 1
        started = time.time()
        wave.pool_before = len(pool)
        policy = None
        self.split_used = None
        if self.llm_probe is not None:
            from act.pipeline.verification import llm_probe
            policy = self.llm_probe.begin_wave(llm_probe.build_frontier_stats(
                wave_index=self.wave_index, pool_size=len(pool), effective_batch=run.effective_batch,
                remaining_nodes=remaining_nodes, elapsed_s=elapsed,
                remaining_s=max(0.0, self.budget.seconds - elapsed), input_widths=self.branch_plan.last_input_widths,
            ))
            if policy.k_requested is not None:
                wave.k_requested = max(1, min(policy.k_requested, len(pool), run.effective_batch, remaining_nodes))

        if not next_block:
            planned_k = run.planner.plan_wave(pool, wave.k_requested)
            if run.planner.active and 0 < planned_k < wave.k_requested:
                run.effective_batch = planned_k
            wave.k_requested = planned_k
            if not planned_k or pool.empty:
                if pool.empty:
                    self._trace(wave, k=0)
                    return False
                raise BudgetOutOfMemory("one wave lane exceeds memory budget")
            wave.original_batch = pool.pop(batch_size=planned_k)
            if wave_blocks is not None:
                wave.original_batch = wave_blocks.split(wave.original_batch)
        assert wave.original_batch is not None
        wave.k_actual = wave.original_batch.batch_size
        if self.trace is not None:
            wave.batch_max_depth = int(wave.original_batch.depths.max().item())
        batch = wave.original_batch.to(self.root_bounds.lb.device) if run.planner.active else wave.original_batch
        if self.bounder.phase_cuts is not None and config.phase_cuts:
            batch = self.bounder.phase_cuts.apply(batch)
        bound = self.bounder.solve(wave, batch, policy)
        if bound is None:
            pool.push(batch)
            self._trace(wave)
            return False

        outcome = self._witness(wave, bound)
        if outcome is not None:
            return outcome
        unresolved_idx = self._learn(wave, bound)
        if unresolved_idx.numel():
            outcome = self._branch(wave, bound, unresolved_idx, policy, remaining_nodes, elapsed)
            if outcome is not None:
                return outcome
        wave.commit(batch)
        self._finish(wave, bound, policy, started)
        return True

    def _trace_oom(self, wave: WaveTransaction) -> None:
        if self.trace is not None and len(self.trace) == wave.trace_before:
            self._trace(wave, k=wave.k_actual or min(wave.run.effective_batch, wave.pool_before))

    def run(self) -> VerifyResult:
        """Retry OOM outside the failed solve stack, with its original domains intact."""
        run, planner = self.frontier, self.frontier.planner
        while not run.pool.empty or (run.wave_blocks is not None and run.wave_blocks.pending):
            elapsed = self.budget.elapsed()
            remaining_nodes = self.config.max_nodes - run.processed
            if elapsed >= self.budget.seconds or remaining_nodes <= 0:
                break
            wave = WaveTransaction(run, remaining_nodes, len(self.trace) if self.trace is not None else 0)
            if self.climb is not None and self.copies is not None and self.climb_pool is not None:
                wave.pass_start = self.climb.metrics.pass_counts()
                wave.copy_start = self.copies.copied
                self.copies.wave_by_field.clear()
                self.climb_pool.observe_climb_storage()
            if self.progress_emitter is not None:
                self.progress_emitter.begin_wave()
            with (self.syncs.count() if self.syncs is not None else nullcontext()), planner.wave():
                outcome = self._wave(wave, elapsed)
                if isinstance(outcome, VerifyResult):
                    return outcome
                if not outcome:
                    break
                if planner.active and wave.wave_committed:
                    wave.release()

            if planner.wave_oom:
                # Recovery never retains references to temporary bounds, splits or LP results.
                run.iteration = max(run.iteration, wave.iteration_before + 1)
                self.bounder.presolve = None
                if not wave.recover(lambda wave=wave: self._trace_oom(wave)):
                    break
            del wave
        return self._final_result()

    def _final_result(self) -> VerifyResult:
        """An empty queue certifies only if no operation lost an unresolved domain."""
        run, retired = self.frontier, self.frontier.retired
        pool_remaining = run.remaining
        exhausted_time = self.budget.elapsed() >= self.budget.seconds
        exhausted_nodes = run.processed >= self.config.max_nodes
        keep_rows = self.bounder.spec_keep_rows
        spec_rows_kept = int(keep_rows.numel()) if keep_rows is not None else None
        complete = (
            not retired.any_dropped_max_depth
            and not run.any_dropped_frontier_cap
            and not retired.any_retired_no_relu_candidate
            and not retired.any_retired_terminal
            and not retired.unsplittable_inputs
            and not run.any_oom_exhausted
            and run.planner.evicted_nodes == 0
            and pool_remaining == 0
        )
        status = VerifyStatus.CERTIFIED if complete else VerifyStatus.UNKNOWN
        reason = "all_resolved_unsat"
        if not complete:
            if pool_remaining > 0 and (exhausted_time or exhausted_nodes):
                reason = "budget_exhausted_with_unproven_subboxes"
            elif run.any_oom_exhausted:
                reason = "out_of_memory"
            elif run.planner.evicted_nodes:
                reason = "frontier_memory_eviction"
            elif run.any_dropped_frontier_cap:
                reason = "frontier_cap_eviction"
            elif retired.unsplittable_inputs:
                reason = "no_representable_input_split"
            elif retired.any_retired_terminal:
                reason = "terminal_lp_unproved_retirement"
            elif retired.any_retired_no_relu_candidate:
                reason = "climb_retired_without_relu_candidate"
            elif retired.any_dropped_max_depth:
                reason = "max_depth_unproved_retirement"
            else:
                reason = "budget_exhausted_with_unproven_subboxes"
        if self.progress_emitter is not None:
            self.progress_emitter.finish_terminal(
                wave=run.iteration, status=status.name, reason=reason, frontier_size=pool_remaining,
            )
        return VerifyResult(status, metadata={
            "nodes": run.processed,
            "spec_rows_kept": spec_rows_kept,
            "pool_remaining": pool_remaining,
            "iterations": run.iteration,
            "exhausted_budget_time": exhausted_time,
            "exhausted_budget_nodes": exhausted_nodes,
            "nodes_minted": run.node_counter,
            "any_dropped_frontier_cap": run.any_dropped_frontier_cap,
            **({} if complete else {"unrequeued_oom_nodes": run.pending_oom_nodes, "reason": reason}),
            **self._branching_metadata(),
        })


@torch.no_grad()
def verify_bab(
    net: Net,
    solver: Solver,
    config: Optional[BaBConfig] = None,
    *,
    max_depth: Optional[int] = None,
    max_nodes: Optional[int] = None,
    max_subproblems: Optional[int] = None,
    time_budget_s: Optional[float] = None,
    timelimit: Optional[float] = None,
    dual_config: Optional[DualConfig] = None,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> VerifyResult:
    """Single-solver Branch-and-Bound entry: one subproblem per iteration.

    Thin wrapper over ``verify_bab_batched`` with K=1. Constructs a solver factory
    from the supplied solver instance's type so each BaB iteration gets a fresh
    instance. Prefer ``verify_bab_batched`` directly for batched (K>1) solving.
    """
    if config is None:
        config = BaBConfig(
            max_depth=max_depth if max_depth is not None else 20,
            max_nodes=(max_nodes or max_subproblems or 2000),
        )
    budget = (
        time_budget_s if time_budget_s is not None
        else (timelimit if timelimit is not None else 100.0)
    )
    solver_tier = config.solver_tier
    if solver_tier not in VALID_SOLVER_TIERS:
        raise ValueError(
            f"Unknown solver_tier={solver_tier!r}. Valid: {VALID_SOLVER_TIERS}."
        )
    solver_type = type(solver)
    return verify_bab_batched(
        net=net,
        solver_factory=lambda: solver_type(),
        config=config,
        max_batch_size=1,
        time_budget_s=budget,
        dual_config=dual_config,
        trace=trace,
    )


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    from act.back_end.net_factory import LAYER_TESTING_SPECS, NetFactory
    from act.config.config import BackendConfig
    from act.util.device_manager import get_default_dtype, initialize_device

    BASE_TRACE_KEYS = frozenset({
        "iter", "K", "pool_before", "pool_after", "pruned_unsat", "branched",
        "falsified_lane", "max_depth", "spec_rows_kept", "elapsed_s",
    })

    def _assert_trace_schema(trace: List[Dict[str, Any]], climb_enabled: bool) -> None:
        """Every wave row keeps the base fields; only CLIMB runs add climb_* counters."""
        extra = {key for row in trace for key in row} - BASE_TRACE_KEYS
        assert all(BASE_TRACE_KEYS <= row.keys() for row in trace)
        if climb_enabled:
            assert all(key.startswith("climb_") for key in extra), extra
        else:
            assert not extra, extra

    initialize_device("cpu", "float64")
    torch.set_num_threads(1)
    _ = torch.manual_seed(42)
    with TemporaryDirectory(prefix="act-bab-shared-") as directory:
        factory = NetFactory(BackendConfig.from_yaml().generation.net_factory,
                             output_dir=directory, write_manifest=False)
        upper = torch.ones(1, 1, dtype=get_default_dtype())
        from act.back_end.bab.frontier_memory import (
            MemoryBudget, PER_CLASS_ALPHA_MAX_BYTES, WARM_STATE_MAX_BYTES_PER_LANE,
        )
        from act.back_end.solver.solver_dual import MixedAlpha
        from dataclasses import fields

        # Statistics visit backing storage, not copies or materialized views.
        backing = torch.arange(48, dtype=upper.dtype).reshape(4, 12)
        assert tensor_storage_bytes((backing[:1, :2], backing[2:, 3:])) == backing.untyped_storage().nbytes()
        # A shared box keeps the stored row's own column stride: a column slice is not contiguous.
        from act.back_end.bab.node import _gather_box
        column = backing[:, 1]
        shared_column = _shared_box(column, 3)
        assert shared_column.stride(0) == 0 and torch.equal(shared_column, column.expand(3, -1))
        assert torch.equal(_gather_box(shared_column, torch.tensor([0, 2])), column.expand(2, -1))
        transport = SubproblemBatch(
            lb=backing[:2, :2], ub=backing[:2, :2] + 1,
            depths=torch.tensor([1, 2]), node_id=torch.tensor([1, 2]),
            parent_id=torch.tensor([-1, -1]), decision_literals=torch.tensor([[1, 0], [2, -1]]),
            parent_margins=upper.new_tensor([.2, .3]), lower_bound=upper.new_tensor([-.1, .4]),
            incremental_alpha={2: {"nested": [upper.new_full((2, 3, 2), .5)]}},
            incremental_eta={2: upper.new_zeros((2, 3, 2))},
            split_signs={2: upper.new_ones((2, 3, 2))},
        )
        pool_factories = (
            RandomBounding, lambda: TopKBounding(SAOrder()),
            lambda: DiverseTopKBounding(SAOrder()), lambda: MCTSBounding(SAOrder()),
        )
        for make_pool in pool_factories:
            state_pool = make_pool()
            state_pool.push(transport)
            with (
                patch.object(SubproblemBatch, "select", side_effect=AssertionError("statistics allocated")),
                patch.object(TopKBounding, "view_all", side_effect=AssertionError("statistics gathered")),
            ):
                assert state_pool.storage_bytes() == tensor_storage_bytes(state_pool.resident_tensors())
                assert state_pool.projected_push_bytes(transport) > 0
            state_pool.to("cpu")
            transported = state_pool.pop(2)
            assert transported.node_id is not None
            transported = transported.select(torch.argsort(transported.node_id))
            for field in fields(transport):
                expected, actual = getattr(transport, field.name), getattr(transported, field.name)
                if isinstance(expected, torch.Tensor):
                    assert torch.equal(expected, actual), (type(state_pool), field.name)
                elif isinstance(expected, dict):
                    assert all(torch.equal(a, b) for a, b in zip(
                        _alpha_tree_leaves(expected), _alpha_tree_leaves(actual),
                    ))
            state_pool.push(transported)
            state_pool.drop_warm_state()
            dropped_state = state_pool.pop(2)
            assert dropped_state.incremental_alpha is dropped_state.incremental_eta is None
            assert dropped_state.warm_state_present is not None
            assert not bool(dropped_state.warm_state_present.any())
            assert dropped_state.split_signs is not None
            state_pool.push(dropped_state)
            assert state_pool.evict_to(0) == 2 and state_pool.empty

            # Failure on a late allocation leaves payload and scheduling intact.
            for operation in ("push", "pop"):
                atomic_pool = make_pool()
                atomic_pool.push(transport)
                resident_ids = tuple(id(t) for t in atomic_pool.resident_tensors())
                parents_before = dict(atomic_pool.parent) if isinstance(atomic_pool, MCTSBounding) else None
                schedule_before = vars(atomic_pool.order).copy() if isinstance(atomic_pool, TopKBounding) else None
                allocs = [0]
                allocator = torch.cat if operation == "push" else torch.Tensor.index_select

                def fail_late(*args: Any, **kwargs: Any) -> torch.Tensor:
                    """Fail after earlier output tensors have already allocated."""
                    allocs[0] += 1
                    if allocs[0] == 4:
                        raise torch.cuda.OutOfMemoryError("injected late allocation")
                    return allocator(*args, **kwargs)

                target, attribute = (torch, "cat") if operation == "push" else (torch.Tensor, "index_select")
                try:
                    with patch.object(target, attribute, fail_late):
                        if operation == "push":
                            atomic_pool.push(replace(transport, node_id=torch.tensor([3, 4])))
                        else:
                            atomic_pool.pop(1)
                except torch.cuda.OutOfMemoryError:
                    pass
                else:
                    raise AssertionError((type(atomic_pool), operation, allocs))
                assert tuple(id(t) for t in atomic_pool.resident_tensors()) == resident_ids
                assert len(atomic_pool) == 2
                if isinstance(atomic_pool, MCTSBounding):
                    assert atomic_pool.parent == parents_before
                if isinstance(atomic_pool, TopKBounding):
                    assert vars(atomic_pool.order) == schedule_before

        nested_warm = transport.select(torch.tensor([0]))
        nested_cold = replace(
            transport.select(torch.tensor([1])),
            incremental_alpha={2: {"nested": [upper.new_full((1, 3, 2), .6)], "missing": upper}},
            incremental_eta=None, split_signs=None, warm_state_present=torch.tensor([True]),
        )
        missing = nested_warm.concat(nested_cold)
        assert missing.warm_state_present is not None
        assert missing.warm_state_present.tolist() == [False, True]
        assert missing.incremental_eta is not None and not bool(missing.incremental_eta[2][1].any())
        assert missing.split_signs is not None and not bool(missing.split_signs[2][1].any())
        assert allow_per_class_alpha(PER_CLASS_ALPHA_MAX_BYTES)
        assert not allow_per_class_alpha(PER_CLASS_ALPHA_MAX_BYTES + 1)
        assert allow_warm_state(2 * WARM_STATE_MAX_BYTES_PER_LANE, 2)
        assert not allow_warm_state(2 * WARM_STATE_MAX_BYTES_PER_LANE + 1, 2)

        inactive = FrontierMemoryPlanner(upper.device, .6, True, 100)
        inactive_pool = TopKBounding()
        with patch("torch.cuda.mem_get_info", side_effect=AssertionError("CPU queried CUDA")):
            assert inactive.plan_wave(inactive_pool, 4) == 4
            assert inactive.prepare_push(inactive_pool, transport) is transport
            assert inactive.begin_bound() == 0
        calibration_pool = TopKBounding()
        calibration_pool.push(SubproblemBatch.from_bounds(Bounds(
            -upper.expand(16, -1), upper.expand(16, -1),
        )))
        calibrated = FrontierMemoryPlanner(upper.device, .6, False, 10000)
        calibrated.active = True
        allocator_peak = [10_000_000]  # old root peak is not marginal wave memory
        with (
            patch("torch.cuda.memory_allocated", return_value=2000),
            patch("torch.cuda.reset_peak_memory_stats",
                  side_effect=lambda *_: allocator_peak.__setitem__(0, 2000)),
        ):
            bound_start = calibrated.begin_bound()
        allocator_peak[0] = max(allocator_peak[0], 2200)
        calibrated.observe_wave(allocator_peak[0] - bound_start, 2)
        batch_limit = BaBConfig(auto_batch_floor=1, auto_batch_cap=16)
        expected_k = auto_recalibrate_batch(200, 2, batch_limit, budget_bytes=1000)
        with patch.object(calibrated, "snapshot", return_value=MemoryBudget(1000, 0, 0, 0, 0, 0)):
            assert calibrated.plan_wave(calibration_pool, 16) == expected_k == 10
            calibrated.observe_wave(40, 2)
            assert calibrated.plan_wave(calibration_pool, 16) == 10
            calibrated.observe_wave(600, 3)
            assert calibrated.plan_wave(calibration_pool, 16) == 5
        # Script pressure by byte state, not timing or actual accelerator use.
        pressure_pool = TopKBounding()
        pressure_pool.push(transport)
        simulated = FrontierMemoryPlanner(upper.device, .6, False, 100)
        simulated.active = True
        def pressure_snapshot(*args: Any, **kwargs: Any) -> MemoryBudget:
            """Warm storage is relieved before shrinking the requested wave."""
            resident_pressure = pressure_pool._resident_batch()
            assert resident_pressure is not None
            warm = resident_pressure.incremental_alpha is not None
            return MemoryBudget(250 if not warm else 50, 0, 0, 0, 0, 0)
        with patch.object(simulated, "snapshot", side_effect=pressure_snapshot):
            assert simulated.plan_wave(pressure_pool, 4) == 2
        assert simulated.warm_drop_count == simulated.wave_shrinks == 1
        assert simulated.evicted_nodes == 0 and len(pressure_pool) == 2
        with patch.object(simulated, "snapshot", side_effect=lambda *_args, **_kw:
                          MemoryBudget(100, 0, 100 * len(pressure_pool), 0, 0, 0)):
            assert simulated.plan_wave(pressure_pool, 1) == 1
        assert simulated.evicted_nodes == 2 and pressure_pool.empty
        offloader = FrontierMemoryPlanner(upper.device, .6, True, 100)
        offloader.active = True
        pressure_pool.push(transport)
        with (
            patch.object(offloader, "_host_available", return_value=10**9),
            patch.object(offloader, "snapshot", side_effect=lambda *_args, **_kw:
                         MemoryBudget(1000 if offloader.offloaded else 0, 0, 0, 0, 0, 0)),
        ):
            assert offloader.plan_wave(pressure_pool, 4) == 4
        assert offloader.offload_count == 1 and offloader.warm_drop_count == 0
        byte_probe = FrontierMemoryPlanner(upper.device, .6, False, 100)
        owned_bytes = tensor_storage_bytes((*pressure_pool.resident_tensors(), *transport.tensors()))
        with (
            patch("torch.cuda.mem_get_info", side_effect=[(5000, 10000), (1000, 10000)]),
            patch("torch.cuda.memory_reserved", return_value=2000),
            patch("torch.cuda.memory_allocated", return_value=owned_bytes + 500),
        ):
            first_budget = byte_probe.snapshot(pressure_pool, transport, (transport.lb,), temporary=77)
            changed_budget = byte_probe.snapshot(pressure_pool, transport, (transport.lb,), temporary=77)
        assert first_budget.outside == changed_budget.outside == 500
        assert first_budget.inflight == 0 and first_budget.temporary == 77
        assert first_budget.limit == 6000 and changed_budget.limit == 2700
        assert byte_probe.pop_temporary(pressure_pool) >= sum(
            t.numel() * t.element_size() for t in pressure_pool.resident_tensors()
        )
        byte_probe.active = True
        with patch.object(byte_probe, "snapshot", side_effect=lambda pool, incoming=None, inflight=(), temporary=0:
                          MemoryBudget(100000, 0, len(pool) * 100000, 0, 0, temporary)):
            try:
                byte_probe.prepare_push(pressure_pool, transport)
            except torch.cuda.OutOfMemoryError:
                pass
            else:
                raise AssertionError("push peak ignored before K backoff")
            assert len(pressure_pool) == 2 and byte_probe.evicted_nodes == 0
            byte_probe.prepare_push(pressure_pool, transport, allow_evict=True)
        assert pressure_pool.empty and byte_probe.evicted_nodes == 2

        # Two revived parents must stay genuinely cold when K=1 leaves one
        # pending while the first parent's real solve pushes warm children.

        cold_net = factory.create_network(
            "merge_cold_lifecycle", LAYER_TESTING_SPECS["layer_testing_climb_reuse"]()
        )
        cold_config = BaBConfig(
            climb_enabled=True, solver_tier="dual_alpha_eta", branching_method="babsr",
            bounding="depth_bound_blend", root_bounds_reuse="plain",
            climb_merge_enabled=True, climb_presplit_propagation_enabled=False,
        )
        cold_session = ClimbSession(cold_config, cold_net, OutKind.LINEAR_LE)
        cold_lid = cold_session.codec.layer_ids[0]
        cold_box = seed_from_input_specs(gather_input_spec_layers(cold_net))
        cold_siblings = SubproblemBatch(
            lb=cold_box.lb.expand(3, -1).clone(), ub=cold_box.ub.expand(3, -1).clone(),
            depths=torch.full((3,), 2, dtype=torch.long),
            split_signs={cold_lid: upper.new_tensor([
                [[-1., 1.]], [[-1., -1.]], [[1., -1.]],
            ])},
            decision_literals=torch.tensor([[-1, 2], [-1, -2], [1, -2]]),
            node_id=torch.tensor([11, 12, 21]), parent_id=torch.tensor([10, 10, 20]),
        )
        cold_pool = TopKBounding()
        cold_pool.push(cold_siblings)
        cold_session._insert_cores(torch.tensor([[1, 2]]))
        cold_session.before_pop(cold_pool)
        assert cold_session.metrics.merged_pairs == 1
        # The merged row keeps a finite rank, so select it rather than rely on order.
        cold_rows = cold_pool.pop(len(cold_pool))
        merged_row = cold_rows.split_signs[cold_lid][:, 0, 0] == 0
        cold_active = cold_rows.select(torch.where(merged_row)[0])
        cold_pool.push(cold_rows.select(torch.where(~merged_row)[0]))
        assert cold_active.batch_size == 1 and cold_active.node_id is not None
        cold_base, _, _ = compute_forward_bounds(cold_net, cold_active.lb, cold_active.ub)
        cold_result = _solve_dual_batch(
            net=cold_net, assert_layer=cold_net.layers[-1],
            batched_bounds=Bounds(cold_active.lb, cold_active.ub),
            k_actual=1, batch=cold_active, config=cold_config,
            dual_config=DualConfig(n_iters=0), optimize=True, root_bounds_dict=cold_base,
        )
        assert cold_result.solution.statuses == (SolveStatus.SAT,)
        warm_children, child_parents = split_neurons(
            cold_active, cold_net, torch.tensor([[cold_lid]]), torch.tensor([[0]]), 1,
        )
        assert warm_children.incremental_alpha is not None
        warm_children.node_id = torch.tensor([31, 32])
        warm_children.parent_id = cold_active.node_id[child_parents]
        cold_pool.push(warm_children)
        cold_pool.replace_all(cold_pool.view_all())
        # A lane without warm state stays cold beside warm lanes; zero padding is never a warm start.
        frontier = cold_pool.view_all()
        assert frontier.node_id is not None and frontier.warm_state_present is not None
        assert frontier.warm_state_present.tolist() == (frontier.node_id >= 31).tolist()
        cold_pool.pop(len(cold_pool))
        cold_pool.push(warm_children)
        assert cold_pool.pop().incremental_alpha is not None
        from act.back_end.bab.branching.multi_split import _collect_neuron_candidates

        steering_spec = LAYER_TESTING_SPECS["layer_testing_climb_reuse"]()
        steering_spec["layers"][2]["params"].update(
            out_features=4, weight=upper.new_tensor([[1., 0.], [1., 0.], [1., 0.], [0., 0.]]),
            bias=upper.new_tensor([0., 0., 0., 2.]),
        )
        steering_spec["layers"][4]["params"].update(
            in_features=4, weight=upper.new_tensor([[1., -1., 0., 0.]]),
        )
        steering_net = factory.create_network("steering_consumers", steering_spec)
        steering_box = seed_from_input_specs(gather_input_spec_layers(steering_net))
        scoring_batch = SubproblemBatch.from_bounds(steering_box)
        scoring_bounds, _, _ = compute_forward_bounds(steering_net, scoring_batch.lb, scoring_batch.ub)
        consumer = ClimbSession(BaBConfig(climb_steer=True), steering_net, OutKind.LINEAR_LE)
        score_lid = consumer.codec.layer_ids[0]
        consumer.library.insert(torch.tensor([[1]]))
        scoring_nu = {score_lid: upper.new_tensor([[[.2, .4, .6, 100.]]])}
        for steer, selected in ((None, 2), (consumer.steer_scores, 0)):
            candidates = _collect_neuron_candidates(scoring_batch, scoring_bounds, scoring_nu, steer)
            assert candidates is not None and torch.isneginf(candidates[0][0, 3])
            decision = gain_tested_decision(
                scoring_batch, steering_net, steering_net.layers[-1],
                BaBConfig(solver_tier="dual_alpha_eta"), DualConfig(n_iters=0),
                None, scoring_bounds, scoring_bounds, scoring_nu, (2,),
                _solve_dual_batch, n_candidates=1, steer=steer,
            )
            assert decision is not None and decision.neuron_idx is not None
            assert decision.neuron_idx.item() == selected
            joint = _multi_split_from_decision(
                scoring_batch, steering_net, scoring_bounds, scoring_nu, 2, steer,
            )
            assert joint is not None and joint[0].split_signs is not None
            chosen = joint[0].split_signs[score_lid].ne(0).any(0).any(0)
            assert torch.equal(chosen, torch.tensor(
                [steer is not None, steer is None, True, False], device=chosen.device,
            ))
        assert scoring_batch.split_signs is None
        assert torch.equal(scoring_batch.lb, steering_box.lb)
        assert torch.equal(scoring_batch.ub, steering_box.ub)
        # Closed unsafe sets own the tie. Exercise both ALL and EXISTS row
        # reductions, finite proofs and the actual interval/dual/BaB surfaces.
        from act.back_end.solver.solver_dual import certification_tolerance
        from act.back_end.transfer_functions import set_solver_mode
        from act.back_end.verifier import verify_once

        for precision in ("float32", "float64"):
            initialize_device("cpu", precision)
            ref = torch.ones(2, 2, dtype=get_default_dtype())
            band = certification_tolerance(ref)
            for kind in (
                OutKind.TOP1_ROBUST, OutKind.MARGIN_ROBUST,
                OutKind.UNSAFE_LINEAR, OutKind.LINEAR_LE, OutKind.RANGE,
            ):
                closed = kind in OutputSpec.CLOSED_KINDS
                for slack, expected in (
                    (ref * 0, not closed), (band * .5, not closed),
                    (band * 2, True), (-band, False),
                    (ref * torch.nan, False), (ref * torch.inf, False),
                    (-ref * torch.inf, False),
                ):
                    assert bool((~unproven_spec_rows(slack, kind, ref) == expected).all())
                mixed = band * 2
                mixed[0, 0] = -1
                rows = ~unproven_spec_rows(mixed, kind, ref)
                reduced = rows.any(1) if kind == OutKind.UNSAFE_LINEAR else rows.all(1)
                assert reduced.tolist() == [kind == OutKind.UNSAFE_LINEAR, True]
            tie_spec = LAYER_TESTING_SPECS["layer_testing_climb_reuse"]()
            tie_spec["layers"] = tie_spec["layers"][:3] + [{
                "kind": "ASSERT", "params": {"kind": "TOP1_ROBUST", "y_true": 0},
            }]
            tie_net = factory.create_network(f"tie_{precision}", tie_spec)
            tie_bounds = seed_from_input_specs(gather_input_spec_layers(tie_net))
            tie_forward, _, _ = compute_forward_bounds(
                tie_net, tie_bounds.lb, tie_bounds.ub
            )
            for mode in ("interval", "dual"):
                set_solver_mode(mode)
                assert verify_once(tie_net)[0].status != VerifyStatus.CERTIFIED
            assert not bool(DualSolver().evaluate_spec(
                tie_net, OutputSpec(OutKind.TOP1_ROBUST, y_true=torch.tensor([0])),
                num_classes=2, bounds_dict=tie_forward,
            ).certified.any())
            verdict_tie = verify_bab_batched(
                tie_net, DualSolver,
                BaBConfig(solver_tier="dual_alpha", max_depth=1, max_nodes=3),
                max_batch_size=2, time_budget_s=30, dual_config=DualConfig(n_iters=1),
            )
            assert verdict_tie.status != VerifyStatus.CERTIFIED
            equality = LAYER_TESTING_SPECS["layer_testing_climb_admission"]()
            equality["layers"][-1]["params"].update(c=[0.], d=0.)
            equality_net = factory.create_network(f"equality_{precision}", equality)
            for mode in ("interval", "dual"):
                set_solver_mode(mode)
                assert verify_once(equality_net)[0].status == VerifyStatus.CERTIFIED
        initialize_device("cpu", "float64")
        set_solver_mode("dual")
        # Root symbolic frames are intentionally not reused for child boxes:
        # their coordinates may have reset. Finite-p geometry stays original.
        lp_net = factory.create_network(
            "replay_geometry", LAYER_TESTING_SPECS["layer_testing_lp_dense"]()
        )
        lp_box = seed_from_input_specs(gather_input_spec_layers(lp_net))
        lp_root, lp_frame, _ = compute_forward_bounds(lp_net, lp_box.lb, lp_box.ub)
        assert lp_frame is not None and lp_net.input_geometry is not None
        saved_radii = lp_net.input_geometry.radii.clone()
        half = SubproblemBatch.from_bounds(lp_box).concat(SubproblemBatch.from_bounds(lp_box))
        half.lb[0, 0] = 0
        half.ub[1, 0] = 0
        half.depths += 1
        # Retained zero signs must not trick root reuse into changing the balls.
        half.split_signs = {}
        geometry_result: Optional[torch.Tensor] = None
        for reuse in ("none", "plain", "split_refresh", "split_refresh_linear"):
            lp_result = _solve_dual_batch(
                net=lp_net, assert_layer=get_assert_layer(lp_net),
                batched_bounds=Bounds(half.lb.reshape(2, 2, 2), half.ub.reshape(2, 2, 2)),
                k_actual=2, batch=half, config=BaBConfig(root_bounds_reuse=reuse),
                dual_config=DualConfig(n_iters=0), optimize=False,
                root_bounds_dict=lp_root if reuse != "none" else None,
            )
            assert torch.allclose(lp_result.lower_bounds, half.lb.new_full((2,), .25))
            assert torch.equal(lp_net.input_geometry.radii, saved_radii)
            if reuse == "none":
                geometry_result = lp_result.lower_bounds
            else:
                assert geometry_result is not None
                assert torch.equal(lp_result.lower_bounds, geometry_result)
        # Shared [B,n] alpha must broadcast child eta/signs over both spec rows.
        spec = LAYER_TESTING_SPECS["layer_testing_climb_reuse"]()
        spec["layers"][-1]["params"].update(c=[[1.], [-1.]], d=[.1, .1])
        net = factory.create_network("shared_multirow", spec)
        layout_spec = LAYER_TESTING_SPECS["layer_testing_climb_reuse"]()
        layout_spec["layers"][-1]["params"].update(c=[[1.], [-1.], [.5]], d=[.1, .1, .2])
        layout_net = factory.create_network("mixed_three_rows", layout_spec)
        layout_box = seed_from_input_specs(gather_input_spec_layers(layout_net))
        layout_lid = next(layer.id for layer in layout_net.layers if layer.kind == LayerKind.RELU)
        shared_lane = SubproblemBatch(
            lb=layout_box.lb, ub=layout_box.ub, depths=torch.ones(1, dtype=torch.long),
            incremental_alpha={layout_lid: upper.new_full((1, 2), .25)},
            incremental_eta={layout_lid: upper.new_zeros((1, 1, 2))},
            split_signs={layout_lid: upper.new_zeros((1, 1, 2))},
        )
        per_row_lane = replace(
            shared_lane, incremental_alpha={layout_lid: upper.new_tensor([[[.3, .6], [.4, .7], [.5, .8]]])},
            incremental_eta={layout_lid: upper.new_zeros((1, 3, 2))},
            split_signs={layout_lid: upper.new_zeros((1, 3, 2))},
        )
        mixed_pool = TopKBounding()
        mixed_pool.push(shared_lane)
        mixed_pool.push(per_row_lane)
        mixed_pool.to("cpu")
        mixed_layout = mixed_pool.pop(2)
        assert mixed_layout.incremental_alpha is not None
        assert mixed_layout.warm_state_present is not None
        assert mixed_layout.split_signs is not None and mixed_layout.incremental_eta is not None
        assert isinstance(mixed_layout.incremental_alpha[layout_lid], MixedAlpha)
        assert tensor_storage_bytes(_alpha_tree_leaves(mixed_layout.incremental_alpha)) == (
            8 * upper.element_size() + 2 * 8
        )
        assert bool(mixed_layout.warm_state_present.all())
        assert mixed_layout.split_signs[layout_lid].shape == mixed_layout.incremental_eta[layout_lid].shape == (2, 3, 2)
        layout_config = BaBConfig(solver_tier="dual_alpha_eta")
        layout_dual = DualConfig(n_iters=0, incremental_start_enabled=True)
        def solve_layout(candidate: SubproblemBatch) -> DualBatchResult:
            """Run the real mixed-layout and genuine cold-start consumers."""
            return _solve_dual_batch(
                net=layout_net, assert_layer=get_assert_layer(layout_net),
                batched_bounds=Bounds(candidate.lb, candidate.ub),
                k_actual=candidate.batch_size, batch=candidate,
                config=layout_config, dual_config=layout_dual, optimize=True,
            )
        independent = [solve_layout(shared_lane), solve_layout(per_row_lane)]
        layout_result = solve_layout(mixed_layout)
        assert torch.allclose(layout_result.margins, torch.cat([r.margins for r in independent]))
        assert layout_result.m_specs == 3 and bool(mixed_layout.warm_state_present.all())
        assert layout_result.reference_bounds is not None
        refine_bounds = layout_result.reference_bounds
        refine_solver = DualSolver()
        uncapped = refine_solver.refine_intermediate_bounds_batched(
            layout_net, refine_bounds, mode="all", rows_cap=2, lane_chunk=2,
        )
        two_queries_mib = 8 * sum(
            box.lb[0].numel() * box.lb.element_size() for box in refine_bounds.values()
        ) / 1024**2
        with patch.object(DualSolver, "compute_certified_bound", autospec=True,
                          side_effect=DualSolver.compute_certified_bound) as refine_spy:
            capped = refine_solver.refine_intermediate_bounds_batched(
                layout_net, refine_bounds, mode="all", rows_cap=2, lane_chunk=2,
                max_tensor_mib=two_queries_mib,
            )
        assert len(refine_spy.call_args_list) >= 2
        assert all(torch.equal(capped[lid].lb, box.lb) and torch.equal(capped[lid].ub, box.ub)
                   for lid, box in uncapped.items())
        with patch.object(DualSolver, "compute_certified_bound",
                          side_effect=AssertionError("unaffordable optional refinement")):
            skipped = refine_solver.refine_intermediate_bounds_batched(
                layout_net, refine_bounds, mode="all", max_tensor_mib=1e-12,
            )
        assert all(torch.equal(skipped[lid].lb, box.lb) and torch.equal(skipped[lid].ub, box.ub)
                   for lid, box in refine_bounds.items())
        cold_layout = mixed_layout.drop_warm_state()
        cold_reference = SubproblemBatch(
            lb=cold_layout.lb, ub=cold_layout.ub, depths=cold_layout.depths,
            split_signs=cold_layout.split_signs,
        )
        assert torch.equal(cold_layout.lb, mixed_layout.lb)
        assert cold_layout.split_signs is not None
        assert torch.equal(cold_layout.split_signs[layout_lid], mixed_layout.split_signs[layout_lid])
        with patch.object(DualSolver, "solve_spec_batch", autospec=True,
                          side_effect=DualSolver.solve_spec_batch) as cold_spy:
            cold_result = solve_layout(cold_layout)
        assert cold_spy.call_args.kwargs["incremental_alphas"] is None
        assert cold_spy.call_args.kwargs["incremental_etas"] is None
        assert torch.equal(cold_result.margins, solve_layout(cold_reference).margins)
        from act.back_end.bab.climb import certificate_replay
        replay_cold = replace(mixed_layout, warm_state_present=torch.tensor([True, False]))
        assert layout_result.c_rows is not None and layout_result.thresholds is not None
        with patch.object(DualSolver, "compute_certified_bound",
                          side_effect=AssertionError("cold placeholders replayed")):
            assert certificate_replay(
                net=layout_net, batch=replay_cold, reference_bounds=layout_result.reference_bounds,
                c_rows=layout_result.c_rows, thresholds=layout_result.thresholds,
                m_specs=3, out_kind=OutKind.LINEAR_LE, with_costs=False,
            ) is None

        for mode in ("split_refresh", "split_refresh_linear"):
            for count in (1, 2):
                mode_spec = LAYER_TESTING_SPECS["layer_testing_climb_reuse"]()
                if count == 2:
                    mode_spec["layers"][-1]["params"].update(c=[[1.], [-1.]], d=[.1, .1])
                mode_net = factory.create_network(f"{mode}_{count}", mode_spec)
                mode_box = seed_from_input_specs(gather_input_spec_layers(mode_net))
                mode_base, _, _ = compute_forward_bounds(mode_net, mode_box.lb, mode_box.ub)
                mode_batch = SubproblemBatch.from_bounds(mode_box, depth=1)
                mode_batch = mode_batch.concat(mode_batch)
                mode_batch.split_signs = {
                    3: mode_batch.lb.new_tensor([[[-1., 0.]], [[1., 0.]]]).expand(-1, count, -1).clone()
                }
                mode_config = BaBConfig(
                    solver_tier="dual_alpha_eta", root_bounds_reuse=mode,
                    climb_enabled=True, branching_method="babsr", bounding="depth_bound_blend",
                )
                mode_result = _solve_dual_batch(
                    net=mode_net, assert_layer=get_assert_layer(mode_net),
                    batched_bounds=Bounds(mode_batch.lb, mode_batch.ub),
                    k_actual=2, batch=mode_batch, config=mode_config,
                    dual_config=DualConfig(n_iters=2, per_class_alpha=False),
                    optimize=True, root_bounds_dict=mode_base,
                )
                assert mode_result.m_specs == count
                assert mode_result.base_reference_bounds is not None
                mode_session = ClimbSession(mode_config, mode_net, OutKind.LINEAR_LE)
                mode_session.learn(mode_batch, mode_result.solution.statuses, mode_result, 2)
                if mode == "split_refresh_linear":
                    assert mode_result.solution.statuses == (SolveStatus.UNSAT,) * 2
                    assert mode_session.library.core_count > 0
        # Complement probes use the same solve path and original-domain base
        # as main lanes, with no recursive probing of their learned cores.
        complement_net = factory.create_network(
            "complement", LAYER_TESTING_SPECS["layer_testing_climb_admission"](),
        )
        complement_box = seed_from_input_specs(gather_input_spec_layers(complement_net))
        complement_base, _, _ = compute_forward_bounds(
            complement_net, complement_box.lb, complement_box.ub,
        )
        complement_config = BaBConfig(
            climb_enabled=True, climb_coarsening_enabled=False,
            climb_complement_bounding=True, solver_tier="dual_alpha_eta",
            branching_method="babsr", bounding="depth_bound_blend",
        )

        def solve_complement(candidate: SubproblemBatch, cap: float) -> DualBatchResult:
            """Exercise the real shared bounder and split-free result snapshot."""
            assert torch.equal(candidate.lb, complement_box.lb)
            assert candidate.incremental_alpha is candidate.incremental_eta is None
            result = _solve_dual_batch(
                net=complement_net, assert_layer=get_assert_layer(complement_net),
                batched_bounds=Bounds(candidate.lb, candidate.ub),
                k_actual=candidate.batch_size, batch=candidate,
                config=complement_config, dual_config=DualConfig(n_iters=30),
                optimize=True, root_bounds_dict=complement_base, time_cap=cap,
            )
            assert result.base_reference_bounds is not None
            assert torch.equal(result.base_reference_bounds[2].lb, complement_base[2].lb)
            return result

        for complement_mode in ("split_refresh", "split_refresh_linear"):
            complement_config = replace(complement_config, root_bounds_reuse=complement_mode)
            complement_session = ClimbSession(complement_config, complement_net, OutKind.LINEAR_LE)
            # The inactive core is already checked in climb's real replay smoke.
            complement_session.library.insert(torch.tensor([[-1]]))
            assert complement_session.bound_complements(solve_complement, lambda: 30., 1) == 1
            assert complement_session.metrics.complement_calls == 1
            assert complement_session.library.pack(complement_box.lb.device).shape == (1, 0)
            assert complement_session.bound_complements(solve_complement, lambda: 30., 1) == 0

            missing_base = ClimbSession(complement_config, complement_net, OutKind.LINEAR_LE)
            missing_base.library.insert(torch.tensor([[-1]]))
            try:
                missing_base.bound_complements(
                    lambda candidate, cap: replace(solve_complement(candidate, cap), base_reference_bounds=None),
                    lambda: 30., 1,
                )
            except ValueError as exc:
                assert "base_reference_bounds" in str(exc)
            else:
                raise AssertionError("complement used conditioned bounds as base")
        failing_complement_spec = LAYER_TESTING_SPECS["layer_testing_climb_admission"]()
        failing_complement_spec["layers"][-1]["params"]["c"] = [1.]
        complement_net = factory.create_network("failed_complement", failing_complement_spec)
        complement_base, _, _ = compute_forward_bounds(
            complement_net, complement_box.lb, complement_box.ub,
        )
        failed_complement = ClimbSession(complement_config, complement_net, OutKind.LINEAR_LE)
        failed_complement.library.insert(torch.tensor([[-1]]))
        assert failed_complement.bound_complements(solve_complement, lambda: 30., 1) == 1
        assert torch.equal(failed_complement.library.pack(complement_box.lb.device),
                           torch.tensor([[-1]], device=complement_box.lb.device))
        policy_trace: list[dict[str, int | float | None]] = []
        policy_run = verify_bab_batched(
            net, DualSolver,
            BaBConfig(
                solver_tier="dual_alpha_eta", branching_method="babsr",
                root_bounds_reuse="split_refresh_linear", bounding="depth_bound_blend",
                climb_enabled=True, climb_merge_enabled=True, climb_complement_bounding=True,
                climb_steer=True, climb_coarsening_enabled=False,
                max_nodes=8, max_depth=3,
            ),
            max_batch_size=1, dual_config=DualConfig(
                n_iters=2, per_class_alpha=False, incremental_start_enabled=False,
            ), trace=policy_trace,
        )
        assert policy_run.metadata["nodes"] <= 8
        assert policy_run.metadata["climb_complement_row_passes"] > 0
        assert policy_run.metadata["iterations"] == len(policy_trace)
        assert (sum(int(wave["K"]) for wave in policy_trace if isinstance(wave["K"], int))
                + policy_run.metadata["climb_complement_row_passes"] == policy_run.metadata["nodes"])
        finite_spec = LAYER_TESTING_SPECS["layer_testing_lp_dense"]()
        finite_spec["layers"].insert(-1, {"kind": "RELU", "params": {}})
        finite_net = factory.create_network("linear_finite_p", finite_spec)
        finite_bounds, _, _ = compute_forward_bounds(finite_net, lp_box.lb, lp_box.ub)
        finite_phase = {4: lp_box.lb.new_ones(1, 2, 1)}
        finite_refresh = refresh_bounds(finite_net, finite_bounds, finite_phase, linear=True)
        assert not finite_refresh.linear_refined  # A clamped row gains nothing from a query.
        # The two unit balls each attain 5. Allow outward FP64 rounding only.
        assert 10.0 <= finite_refresh.bounds[4].ub.item() <= 10.0 + 1e-10
        assert finite_net.input_geometry is not None
        assert torch.equal(finite_net.input_geometry.radii, saved_radii)
        trace: list[dict[str, int | float | None]] = []
        verdict = verify_bab_batched(
            net, DualSolver,
            BaBConfig(
                solver_tier="dual_alpha_eta", branching_method="babsr",
                root_bounds_reuse="plain", bounding="depth_bound_blend",
                max_depth=4, max_nodes=16,
            ),
            max_batch_size=4, time_budget_s=60,
            dual_config=DualConfig(n_iters=1, per_class_alpha=False), trace=trace,
        )
        assert verdict.status == VerifyStatus.UNKNOWN
        assert len(trace) > 1
        assert any(wave["K"] > 1 for wave in trace if isinstance(wave["K"], int))

        # A real candidate-less M=2 network remains UNKNOWN with the legacy
        # gate and drains through checked LP proofs when the gate is enabled.
        terminal_config = BaBConfig(
            solver_tier="dual_alpha_eta", branching_method="babsr",
            bounding="depth_bound_blend", climb_enabled=True,
            climb_coarsening_enabled=False, max_depth=4, max_nodes=31,
        )

        with patch("act.back_end.solver.solver_torchlp.solve_terminal_batch") as terminal_solve:
            gate_off = verify_bab_batched(
                net, DualSolver, terminal_config, max_batch_size=4,
                dual_config=DualConfig(n_iters=0),
            )
        assert gate_off.status == VerifyStatus.UNKNOWN
        terminal_solve.assert_not_called()
        assert gate_off.metadata["reason"] == "climb_retired_without_relu_candidate"
        assert "terminal_lp_calls" not in gate_off.metadata
        for climb_enabled in (False, True):
            terminal_trace: List[Dict[str, Any]] = []
            gate_on = verify_bab_batched(
                net, DualSolver, replace(
                    terminal_config, terminal_lp_enabled=True, climb_enabled=climb_enabled,
                ),
                max_batch_size=4, dual_config=DualConfig(n_iters=0), trace=terminal_trace,
            )
            assert gate_on.status == VerifyStatus.CERTIFIED, gate_on.metadata
            assert gate_on.metadata["terminal_lp_certified"] > 0
            assert gate_on.metadata["iterations"] == len(terminal_trace)
            _assert_trace_schema(terminal_trace, climb_enabled)
            assert sum(row["K"] for row in terminal_trace) == gate_on.metadata["nodes"]
        from act.back_end.solver.solver_torchlp import solve_terminal_batch
        import numpy as np
        from scipy import sparse
        from types import SimpleNamespace
        from act.back_end.solver import solver_torchlp as terminal_module

        # Concrete ADD supports three operands, but the reused exporter is
        # binary. A valid Net must not certify a different, truncated graph.
        from act.util.counterexample import concrete_forward
        from act.back_end.solver.solver_gurobi import solve_milp

        add_box = Bounds(upper.new_zeros((1, 1)), upper.new_ones((1, 1)))
        add_layers = [
            Layer(0, "INPUT", {"shape": (1, 1), "dtype": str(upper.dtype)}, [], [0]),
            Layer(1, "INPUT_SPEC", {"kind": "BOX", "lb": add_box.lb, "ub": add_box.ub}, [0], [0]),
            *[Layer(i, "DENSE", {
                "weight": upper.new_ones((1, 1)), "bias": upper.new_zeros(1),
                "in_features": 1, "out_features": 1,
            }, [0], [i - 1]) for i in (2, 3, 4)],
            Layer(5, "ADD", {"x_vars": [1], "y_vars": [2]}, [1, 2, 3], [4]),
            Layer(6, "ASSERT", OutputSpec(
                OutKind.LINEAR_LE, c=upper.new_tensor([1.]), d=upper.new_tensor(2.5),
            ).encode_linear(1, 1, upper.device, upper.dtype), [4], []),
        ]
        add_preds = {0: [], 1: [0], 2: [1], 3: [1], 4: [1], 5: [2, 3, 4], 6: [5]}
        add_succs = {0: [1], 1: [2, 3, 4], 2: [5], 3: [5], 4: [5], 5: [6], 6: []}
        add_net = Net(add_layers, add_preds, add_succs)
        assert concrete_forward(add_net, add_box.ub).item() == 3.
        for prefer_affine in (False, True):
            rejected_add = solve_terminal_batch(add_net, add_box, prefer_affine=prefer_affine)
            assert rejected_add.statuses == (VerifyStatus.UNKNOWN,), rejected_add.statuses
            assert "unsupported_operand" in rejected_add.reasons[0]
        unsafe_add = Net([
            *add_layers[:-1], replace(add_layers[-1], params=OutputSpec(
                OutKind.UNSAFE_LINEAR, c=upper.new_tensor([[-1.]]), d=upper.new_tensor([-2.5]),
            ).encode_linear(1, 1, upper.device, upper.dtype)),
        ], add_preds, add_succs)
        rejected_milp = solve_milp(
            unsafe_add, BaBConfig(milp_escalation=True), deadline=time.monotonic() + 30,
        )
        assert rejected_milp.status == VerifyStatus.UNKNOWN
        assert not rejected_milp.metadata["milp_escalation"]["attempted"]
        for predecessors, inputs in (([2, 3], [1, 2]), ([2, 2], [1, 1])):
            binary_layers = [
                *add_layers[:5], replace(add_layers[5], in_vars=inputs, params={
                    "x_vars": inputs[:1], "y_vars": inputs[1:],
                }), add_layers[-1],
            ]
            binary_preds = {**add_preds, 5: predecessors}
            binary_succs = {**add_succs, 2: [5], 3: [5] if 3 in predecessors else [], 4: []}
            binary_net = Net(binary_layers, binary_preds, binary_succs)
            assert concrete_forward(binary_net, add_box.ub).item() == 2.
            for prefer_affine in (False, True):
                assert solve_terminal_batch(
                    binary_net, add_box, prefer_affine=prefer_affine,
                ).has_lp_certificate(0)
            malformed = Net([
                *binary_layers[:5], replace(binary_layers[5], params={
                    "x_vars": [3], "y_vars": inputs[1:],
                }), binary_layers[-1],
            ], binary_preds, binary_succs)
            assert solve_terminal_batch(malformed, add_box).statuses == (VerifyStatus.UNKNOWN,)

        # Residual proofs, not optimizer labels/objectives, own certification.
        problem = terminal_module._SparseLP(
            sparse.csr_matrix((0, 1)), np.empty(0),
            sparse.csr_matrix([[1.]]), np.array([1.]),
            np.array([-1.]), np.array([1.]),
        )
        objective = np.array([-1.])
        proof_args = (
            problem.eq, problem.eq_rhs, problem.le, problem.le_rhs,
            problem.lb, problem.ub, objective, np.empty(0),
        )
        corrected = terminal_module.certified_lower_bound(*proof_args, np.array([-1.]))
        assert corrected is not None and corrected <= -1.
        for invalid_dual in (1., float("nan"), float("inf")):
            assert terminal_module.certified_lower_bound(
                *proof_args, np.array([invalid_dual]),
            ) is None
        forged_optimizer = SimpleNamespace(
            status=0, fun=1e99, eqlin=SimpleNamespace(marginals=np.empty(0)),
            ineqlin=SimpleNamespace(marginals=np.zeros(1)),
        )
        for optimizer_status in (0, 2):
            forged_optimizer.status = optimizer_status
            assert terminal_module._certificate(
                problem, objective, 0., forged_optimizer, "lp_residual",
                OutKind.LINEAR_LE, upper.new_tensor(1.),
            ) is None
        impossible = replace(
            problem, le=sparse.csr_matrix([[1.], [-1.]]),
            le_rhs=np.array([-.5, -.5]),
        )
        phase_proof = terminal_module._phase_one(impossible, None, upper.new_tensor(1.))
        assert phase_proof is not None and phase_proof.verify()
        assert phase_proof.kind == "phase1_residual"
        assert not replace(phase_proof, le_dual=np.full_like(phase_proof.le_dual, np.nan)).verify()
        assert not replace(phase_proof, lower_bound=float("inf")).verify()
        terminal_box = seed_from_input_specs(gather_input_spec_layers(net))
        twice = Bounds(terminal_box.lb.repeat(2, 1), terminal_box.ub.repeat(2, 1))
        relu_id = next(layer.id for layer in net.layers if layer.kind == LayerKind.RELU)
        fixed_phases = {relu_id: twice.lb.new_tensor(
            [[[1., 1.], [1., 1.]], [[-1., -1.], [-1., -1.]]],
        )}
        generic = solve_terminal_batch(net, twice, fixed_phases, prefer_affine=False)
        affine = solve_terminal_batch(net, twice, fixed_phases)
        assert bool(generic.certified.all()) and bool(affine.certified.all())
        assert generic.statuses == affine.statuses
        assert generic.tiers == ("generic", "generic") and affine.tiers == ("affine", "affine")
        # Rational elimination is the reference: float composition may only relax it.
        with patch("act.back_end.solver.solver_torchlp._chain_reduce", return_value=None):
            rational = solve_terminal_batch(net, twice, fixed_phases)
        assert rational.tiers == ("affine", "affine") and bool(rational.certified.all())
        for chain_proofs, exact_proofs in zip(affine.certificates, rational.certificates):
            for chain_proof, exact_proof in zip(chain_proofs, exact_proofs):
                assert chain_proof.lower_bound <= exact_proof.lower_bound + 1e-9
                assert chain_proof.lower_bound >= exact_proof.lower_bound - 1e-9
        unsupported = solve_terminal_batch(lp_net, lp_box)
        assert unsupported.statuses == (VerifyStatus.UNKNOWN,)
        assert unsupported.reasons == ("unsupported_finite_p_input",)
        with patch("act.back_end.solver.solver_torchlp._solve", side_effect=ImportError("solver unavailable")):
            no_solver = solve_terminal_batch(net, terminal_box)
        assert no_solver.statuses == (VerifyStatus.UNKNOWN,)
        assert no_solver.reasons == ("no_solver",)
        with patch("act.back_end.solver.solver_torchlp._solve", side_effect=TimeoutError("smoke deadline")):
            timed_out = solve_terminal_batch(net, terminal_box)
        assert timed_out.statuses == (VerifyStatus.TIMEOUT,) and not bool(timed_out.certified.any())

        real_bound = _solve_dual_batch
        mixed_seen: List[SubproblemBatch] = []

        def unresolved_bound(**kwargs: Any) -> DualBatchResult:
            """Withhold main proofs to isolate terminal orchestration paths."""
            mixed_seen.append(kwargs["batch"])
            result = real_bound(**kwargs)
            return replace(
                result, row_slack=None,
                solution=replace(
                    result.solution, statuses=(SolveStatus.UNKNOWN,) * kwargs["k_actual"],
                ),
            )

        def mixed_candidates(
            candidate: SubproblemBatch, bounds: Any, nu: Any,
        ) -> torch.Tensor:
            """One mixed K=2 wave: input fallback beside a normal neuron split."""
            assert nu is not None
            if candidate.batch_size == 2:
                assert all(value.shape[0] == 4 for value in nu.values())
                assert candidate.split_signs is not None
                assert all(value.shape[1] == 2 for value in candidate.split_signs.values())
                return torch.tensor([False, True], device=candidate.lb.device)
            return torch.full(
                (candidate.batch_size,), bool((candidate.depths == 0).all()),
                device=candidate.lb.device,
            )

        def unproved_terminal(*args: Any, **kwargs: Any) -> Any:
            """Withhold real LP proofs; status alone must not prune a lane."""
            result = solve_terminal_batch(*args, **kwargs)
            return replace(
                result, statuses=(VerifyStatus.CERTIFIED,) * len(result.statuses),
                certificates=((),) * len(result.statuses),
                reasons=("withheld_certificate",) * len(result.statuses),
            )

        mixed_trace: List[Dict[str, Any]] = []
        with (
            patch(f"{__name__}._solve_dual_batch", unresolved_bound),
            patch(f"{__name__}.lanes_with_relu_candidates", mixed_candidates),
            patch("act.back_end.solver.solver_torchlp.solve_terminal_batch", unproved_terminal),
        ):
            mixed_result = verify_bab_batched(
                net, DualSolver, replace(
                    terminal_config, terminal_lp_enabled=True, provenance_enabled=True,
                    max_depth=2, max_nodes=7,
                ), max_batch_size=4, dual_config=DualConfig(n_iters=0), trace=mixed_trace,
            )
        assert mixed_result.status == VerifyStatus.UNKNOWN
        assert mixed_result.metadata["reason"] == "terminal_lp_unproved_retirement"
        assert mixed_result.metadata["terminal_lp_certified"] == 0
        assert mixed_result.metadata["terminal_input_fallback_lanes"] == 1
        assert mixed_trace[1]["branched"] == 2 and mixed_trace[1]["pool_after"] == 4
        assert mixed_result.metadata["terminal_failure_reasons"] == {"withheld_certificate:max_depth": 4}
        final_mixed = mixed_seen[-1]
        assert final_mixed.batch_size == 4 and final_mixed.split_signs is not None
        narrow = (final_mixed.widths() < 2).any(1)
        assert int(narrow.sum()) == 2
        phases = next(iter(final_mixed.split_signs.values()))
        assert bool((phases[narrow, 0].ne(0).sum(1) == 1).all())
        assert bool((phases[~narrow, 0].ne(0).sum(1) == 2).all())
        assert final_mixed.decision_literals is not None
        assert bool((final_mixed.decision_literals[narrow].ne(0).sum(1) == 1).all())
        assert final_mixed.node_id is not None and final_mixed.parent_id is not None
        assert final_mixed.node_id.unique().numel() == 4
        assert final_mixed.parent_id[narrow].unique().numel() == 1
        with (
            patch(f"{__name__}._solve_dual_batch", unresolved_bound),
            patch(f"{__name__}.lanes_with_relu_candidates", mixed_candidates),
            patch("act.back_end.solver.solver_torchlp.solve_terminal_batch", unproved_terminal),
        ):
            budget_with_retirement = verify_bab_batched(
                net, DualSolver, replace(
                    terminal_config, terminal_lp_enabled=True, max_depth=1, max_nodes=2,
                ), max_batch_size=1, dual_config=DualConfig(n_iters=0),
            )
        assert budget_with_retirement.status == VerifyStatus.UNKNOWN
        assert budget_with_retirement.metadata["pool_remaining"] == 1
        assert budget_with_retirement.metadata["exhausted_budget_nodes"]
        assert budget_with_retirement.metadata["terminal_retired_lanes"] == 1
        assert budget_with_retirement.metadata["reason"] == "budget_exhausted_with_unproven_subboxes"

        # Inject at every owned wave boundary, including after terminal
        # fallback children have been staged but before normal children exist.
        planner_init = FrontierMemoryPlanner.__init__
        real_push, real_pop, real_apply = TopKBounding.push, TopKBounding.pop, SplitDecision.apply

        def simulated_init(self: FrontierMemoryPlanner, *args: Any, **kwargs: Any) -> None:
            """Activate deterministic policy testing without touching CUDA."""
            planner_init(self, *args, **kwargs)
            self.active = True

        for oom_site in ("pop", "solve", "split_after_terminal", "push", "k1", "root"):
            injected = [False]
            requeued: List[SubproblemBatch] = []
            attempted: List[SubproblemBatch] = []
            solved_ids: List[int] = []
            oom_trace: List[Dict[str, Any]] = []

            def observed_pop(self: TopKBounding, batch_size: int = 1) -> SubproblemBatch:
                """A failed pop must leave the original pool untouched."""
                if oom_site == "pop" and batch_size == 2 and not injected[0]:
                    injected[0] = True
                    raise torch.cuda.OutOfMemoryError("injected pop")
                value = real_pop(self, batch_size)
                if value.batch_size == 2 and bool((value.depths == 1).all()):
                    attempted.append(value.select(torch.arange(2)))
                return value

            def observed_push(self: TopKBounding, value: SubproblemBatch) -> None:
                """Record the exact original domains returned by recovery."""
                if oom_site == "push" and value.batch_size == 4 and not injected[0]:
                    injected[0] = True
                    raise torch.cuda.OutOfMemoryError("injected child push")
                if injected[0] and value.batch_size == 2 and bool((value.depths == 1).all()):
                    requeued.append(value)
                real_push(self, value)

            def failing_bound(**kwargs: Any) -> DualBatchResult:
                """Fail one whole K=2 wave, or the first real K=1 wave."""
                candidate = kwargs["batch"]
                if ((oom_site == "solve" and candidate.batch_size == 2)
                        or (oom_site == "k1" and kwargs.get("memory_planner") is not None)
                        or oom_site == "root") and not injected[0]:
                    injected[0] = True
                    raise torch.cuda.OutOfMemoryError("injected bound")
                result = unresolved_bound(**kwargs)
                if candidate.batch_size == 1 and bool((candidate.depths == 1).all()):
                    solved_ids.extend(candidate.node_id.tolist())
                return result

            def failing_split(self: SplitDecision, candidate: SubproblemBatch, network: Net) -> Any:
                """Fail after the sibling terminal fallback has been staged."""
                if (oom_site == "split_after_terminal"
                        and bool((candidate.depths == 1).all()) and not injected[0]):
                    injected[0] = True
                    raise torch.cuda.OutOfMemoryError("injected post-terminal split")
                return real_apply(self, candidate, network)

            with (
                patch.object(FrontierMemoryPlanner, "__init__", simulated_init),
                patch.object(FrontierMemoryPlanner, "begin_bound", return_value=0),
                patch.object(FrontierMemoryPlanner, "snapshot", return_value=MemoryBudget(10**12, 0, 0, 0, 0, 0)),
                patch("torch.cuda.max_memory_allocated", return_value=0),
                patch("torch.cuda.max_memory_reserved", return_value=0),
                patch(f"{__name__}._build_bounding",
                      side_effect=lambda *_args, **_kw: TopKBounding(lambda depths, lower_bound: -depths)),
                patch.object(TopKBounding, "push", observed_push),
                patch.object(TopKBounding, "pop", observed_pop),
                patch.object(SplitDecision, "apply", failing_split),
                patch(f"{__name__}._solve_dual_batch", failing_bound),
                patch(f"{__name__}.lanes_with_relu_candidates", mixed_candidates),
                patch("act.back_end.solver.solver_torchlp.solve_terminal_batch", unproved_terminal),
            ):
                recovered = verify_bab_batched(
                    net, DualSolver, replace(
                        terminal_config, terminal_lp_enabled=True, provenance_enabled=True,
                        climb_enabled=False, frontier_mem_safety=.6, frontier_offload=False,
                        max_depth=3, max_nodes=3,
                    ), max_batch_size=2, dual_config=DualConfig(n_iters=0), trace=oom_trace,
                )
            assert injected[0], oom_site
            assert recovered.status == VerifyStatus.UNKNOWN, (oom_site, recovered.metadata)
            assert recovered.metadata["iterations"] == len(oom_trace)
            _assert_trace_schema(oom_trace, climb_enabled=False)
            if oom_site == "root":
                assert recovered.metadata["reason"] == "root_out_of_memory"
                assert recovered.metadata["nodes"] == 0 and not oom_trace
            elif oom_site == "k1":
                assert recovered.metadata["reason"] == "out_of_memory"
                assert recovered.metadata["nodes"] == recovered.metadata["oom_retries"] == 0
                assert recovered.metadata["pool_remaining"] == 1 and len(oom_trace) == 1
            else:
                assert recovered.metadata["oom_retries"] == 1
                assert recovered.metadata["oom_failures"] == 0
                assert recovered.metadata["nodes"] == 3
                assert recovered.metadata["pool_remaining"] == 4
                assert sorted(solved_ids) == [1, 2], (oom_site, solved_ids)
                assert sum(row["K"] for row in oom_trace) == 5
                if oom_site != "pop":
                    assert len(requeued) == 1 and attempted
                    for field in ("lb", "ub", "depths", "node_id", "parent_id", "decision_literals"):
                        left, right = getattr(attempted[0], field), getattr(requeued[0], field)
                        assert (left is right is None) or torch.equal(left, right), (oom_site, field)
                    assert attempted[0].split_signs is not None and requeued[0].split_signs is not None
                    assert all(torch.equal(value, requeued[0].split_signs[lid])
                               for lid, value in attempted[0].split_signs.items())
                assert recovered.metadata["terminal_input_fallback_lanes"] == 2

        # Pre-pop CLIMB gathers its stale frontier rows: shrinking K cannot relieve it.
        real_before_pop, real_view = ClimbSession.before_pop, TopKBounding.view_all
        real_stale = TopKBounding.propagation_batch
        for remedy in ("offload", "cold", "exhausted"):
            for max_k in (1, 2):
                prepop_pool = TopKBounding()
                prepop_planners: list[FrontierMemoryPlanner] = []
                prepop_failures: list[int] = []
                prepop_pops: list[int] = []
                prepop_cover: list[SubproblemBatch] = []
                prepop_pressure = [False]

                def prepop_init(self: FrontierMemoryPlanner, *args: Any, **kwargs: Any) -> None:
                    """Activate the real policy with deterministic CPU budgets."""
                    simulated_init(self, *args, **kwargs)
                    prepop_planners.append(self)

                def needs_relief(frontier: BoundingStrategy) -> bool:
                    """Model pressure removed by offload or optional-state removal."""
                    resident = frontier._resident_batch()
                    return prepop_pressure[0] and (
                        remedy == "exhausted"
                        or (not prepop_planners[-1].offloaded if remedy == "offload"
                            else resident is not None and resident.incremental_alpha is not None)
                    )

                def prepop_snapshot(
                    self: FrontierMemoryPlanner, frontier: BoundingStrategy, *args: Any, **kwargs: Any,
                ) -> MemoryBudget:
                    """Expose the same pressure to the existing planner."""
                    return MemoryBudget(0 if needs_relief(frontier) else 10**12, 0, 0, 0, 0, 0)

                def prepop_hook(session: ClimbSession, frontier: TopKBounding) -> None:
                    """Enable the real propagation path after the root branches."""
                    if len(frontier) >= 2:
                        prepop_pressure[0] = True
                        if not session.library.core_count:
                            session.library.insert(torch.tensor([[1, 2]]))
                    real_before_pop(session, frontier)

                def prepop_gather(
                    frontier: TopKBounding, revision: int,
                ) -> Optional[tuple[torch.Tensor, SubproblemBatch]]:
                    """Fail the stale-row gather until the real mitigation helps."""
                    if needs_relief(frontier):
                        if not prepop_cover:
                            prepop_cover.append(real_view(frontier))
                        prepop_failures.append(len(frontier))
                        raise torch.cuda.OutOfMemoryError("pre-pop frontier pressure")
                    return real_stale(frontier, revision)

                def prepop_pop(frontier: TopKBounding, batch_size: int = 1) -> SubproblemBatch:
                    """Observe the first actual wave after pre-pop recovery."""
                    if prepop_pressure[0]:
                        prepop_pops.append(batch_size)
                    return real_pop(frontier, batch_size)

                prepop_trace: List[Dict[str, Any]] = []
                with (
                    patch.object(FrontierMemoryPlanner, "__init__", prepop_init),
                    patch.object(FrontierMemoryPlanner, "begin_bound", return_value=0),
                    patch.object(FrontierMemoryPlanner, "snapshot", prepop_snapshot),
                    patch.object(FrontierMemoryPlanner, "_host_available", return_value=10**9),
                    patch("torch.cuda.max_memory_allocated", return_value=0),
                    patch("torch.cuda.max_memory_reserved", return_value=0),
                    patch(f"{__name__}._build_bounding", return_value=prepop_pool),
                    patch(f"{__name__}._solve_dual_batch", unresolved_bound),
                    patch.object(ClimbSession, "before_pop", prepop_hook),
                    patch.object(TopKBounding, "propagation_batch", prepop_gather),
                    patch.object(TopKBounding, "pop", prepop_pop),
                ):
                    prepop_result = verify_bab_batched(
                        cold_net, DualSolver, BaBConfig(
                            solver_tier="dual_alpha_eta", branching_method="babsr",
                            bounding="depth_bound_blend", climb_enabled=True,
                            climb_coarsening_enabled=False, provenance_enabled=True,
                            frontier_mem_safety=.6, frontier_offload=remedy == "offload",
                            max_nodes=3,
                        ), max_batch_size=max_k, dual_config=DualConfig(n_iters=0),
                        trace=prepop_trace,
                    )
                assert prepop_result.status == VerifyStatus.UNKNOWN
                assert prepop_result.metadata["iterations"] == len(prepop_trace)
                _assert_trace_schema(prepop_trace, climb_enabled=True)
                assert prepop_result.metadata["frontier_memory_evicted_nodes"] == 0
                if remedy == "exhausted":
                    assert prepop_result.metadata["reason"] == "out_of_memory"
                    assert prepop_failures == [2, 2] and not prepop_pops
                    assert prepop_result.metadata["nodes"] == 1
                    assert prepop_result.metadata["pool_remaining"] == 2
                    remaining = real_view(prepop_pool)
                    for field in ("lb", "ub", "depths", "node_id", "parent_id", "decision_literals"):
                        assert torch.equal(getattr(prepop_cover[0], field), getattr(remaining, field))
                    assert prepop_result.metadata["oom_failures"] == 1
                else:
                    assert prepop_result.metadata["reason"] != "out_of_memory", (
                        remedy, max_k, prepop_result.metadata
                    )
                    assert prepop_failures == [2] and prepop_pops[0] == max_k
                    assert prepop_result.metadata["nodes"] == 3
                    assert prepop_result.metadata["oom_failures"] == 0
                    if remedy == "offload":
                        assert prepop_result.metadata["frontier_offload_count"] == 1
                    else:
                        assert prepop_result.metadata["frontier_warm_drop_count"] == 1
                assert prepop_result.metadata["oom_retries"] == 1

        # CLIMB frontier replacement belongs to the same transaction as children.
        real_before_split = ClimbSession.before_split
        merge_injected = [False]
        merge_pool = TopKBounding()

        def merge_then_fail(
            session: ClimbSession, frontier: TopKBounding, candidate: SubproblemBatch,
        ) -> tuple[SubproblemBatch, torch.Tensor]:
            """Fail after an actual pending/active sibling pair revives its parent."""
            if not merge_injected[0] and bool((candidate.depths == 1).all()):
                session._insert_cores(torch.tensor([[2]]))
                merged = real_before_split(session, frontier, candidate)
                assert session.metrics.merged_pairs == 1 and merged[0].batch_size == 0
                merge_injected[0] = True
                raise torch.cuda.OutOfMemoryError("after pending-active merge")
            return real_before_split(session, frontier, candidate)

        with (
            patch.object(FrontierMemoryPlanner, "__init__", simulated_init),
            patch.object(FrontierMemoryPlanner, "begin_bound", return_value=0),
            patch.object(FrontierMemoryPlanner, "snapshot", return_value=MemoryBudget(10**12, 0, 0, 0, 0, 0)),
            patch("torch.cuda.max_memory_allocated", return_value=0),
            patch("torch.cuda.max_memory_reserved", return_value=0),
            patch(f"{__name__}._build_bounding", return_value=merge_pool),
            patch(f"{__name__}._solve_dual_batch", unresolved_bound),
            patch.object(ClimbSession, "before_split", merge_then_fail),
        ):
            merge_oom = verify_bab_batched(
                cold_net, DualSolver, BaBConfig(
                    solver_tier="dual_alpha_eta", branching_method="babsr",
                    bounding="depth_bound_blend", climb_enabled=True,
                    climb_merge_enabled=True,
                    frontier_mem_safety=.6, frontier_offload=False, max_nodes=8,
                ), max_batch_size=1, dual_config=DualConfig(n_iters=0),
            )
        resident = merge_pool.view_all()
        assert resident.node_id is not None and resident.decision_literals is not None
        assert merge_injected[0] and set(resident.node_id.tolist()) == {1, 2}
        assert not bool(resident.decision_literals.eq(0).all(1).any())
        assert merge_oom.metadata["climb_merged_pairs"] == 0
        assert merge_oom.metadata["nodes"] == 1 and merge_oom.metadata["pool_remaining"] == 2

        # A real failed frame's tensor must die before recovery allocates.
        import weakref
        temporary_refs: list[weakref.ReferenceType[torch.Tensor]] = []
        live_at_recovery: list[bool] = []
        real_relieve = FrontierMemoryPlanner._relieve

        def fail_with_temporary(**kwargs: Any) -> DualBatchResult:
            """Leave the only strong work-buffer reference in the failing frame."""
            if kwargs.get("memory_planner") is not None:
                temporary = upper.new_ones(1024)
                temporary_refs.append(weakref.ref(temporary))
                raise torch.cuda.OutOfMemoryError("live solver work buffer")
            return unresolved_bound(**kwargs)

        def observe_recovery(planner: FrontierMemoryPlanner, frontier: BoundingStrategy) -> None:
            """Observe lifetime at the first allocating recovery boundary."""
            live_at_recovery.append(temporary_refs[-1]() is not None)
            real_relieve(planner, frontier)

        with (
            patch.object(FrontierMemoryPlanner, "__init__", simulated_init),
            patch.object(FrontierMemoryPlanner, "begin_bound", return_value=0),
            patch.object(FrontierMemoryPlanner, "snapshot", return_value=MemoryBudget(10**12, 0, 0, 0, 0, 0)),
            patch.object(FrontierMemoryPlanner, "_relieve", observe_recovery),
            patch(f"{__name__}._solve_dual_batch", fail_with_temporary),
        ):
            lifetime_result = verify_bab_batched(
                cold_net, DualSolver, BaBConfig(
                    solver_tier="dual_alpha_eta", branching_method="babsr",
                    bounding="depth_bound_blend", frontier_mem_safety=.6,
                    frontier_offload=False,
                ), max_batch_size=1, dual_config=DualConfig(n_iters=0),
            )
        assert live_at_recovery == [False] and temporary_refs[-1]() is None
        assert lifetime_result.status == VerifyStatus.UNKNOWN

        # A deferred merge keeps an offloaded pending pool on its storage device.
        host_siblings = SubproblemBatch(
            cold_box.lb.expand(2, -1), cold_box.ub.expand(2, -1), torch.ones(2, dtype=torch.long),
            node_id=torch.tensor([1, 2]), parent_id=torch.tensor([0, 0]),
            decision_literals=torch.tensor([[-1], [1]]),
            split_signs={cold_lid: upper.new_tensor([[[-1., 0.]], [[1., 0.]]])},
        )
        host_pool = TopKBounding()
        host_pool.push(host_siblings)
        host_session = ClimbSession(
            BaBConfig(climb_merge_enabled=True, climb_presplit_propagation_enabled=False),
            cold_net, OutKind.LINEAR_LE,
        )
        host_session._insert_cores(torch.tensor([[2]]))
        host_session.before_pop(host_pool)
        assert len(host_pool) == 1 and host_session.metrics.merged_pairs == 1
        assert host_pool.view_all().lb.device.type == "cpu"

        warm_host = TopKBounding()
        warm_host.push(SubproblemBatch(
            -upper, upper, torch.zeros(1, dtype=torch.long),
            incremental_alpha={cold_lid: upper.new_ones((1, 512))},
        ))
        restore_planner = FrontierMemoryPlanner(torch.device("meta"), .6, True, 100)
        restore_planner.active = True
        with (
            patch.object(restore_planner, "snapshot", return_value=MemoryBudget(1000, 0, 0, 0, 0, 0)),
            patch.object(restore_planner, "_host_available", return_value=10**9),
        ):
            assert restore_planner.plan_wave(warm_host, 1) == 1
        assert restore_planner.warm_drop_count == 1
        assert warm_host.pop().incremental_alpha is None

        # Adjacent floats and point boxes cannot spawn identical children.
        point = upper.new_tensor([[1.], [0.]])
        adjacent = torch.nextafter(point, torch.full_like(point, torch.inf))
        splittable, _ = _terminal_input_axes(SubproblemBatch.from_bounds(Bounds(point, adjacent)))
        assert not bool(splittable.any())
        # The terminal owner validates this counterexample on the concrete
        # original model; the main bound is deliberately withheld.
        falsified_spec = LAYER_TESTING_SPECS["layer_testing_climb_reuse"]()
        falsified_spec["layers"][-1]["params"]["d"] = -.1
        falsified_net = factory.create_network("terminal_falsified", falsified_spec)
        falsified_trace: List[Dict[str, Any]] = []
        with (
            patch(f"{__name__}._solve_dual_batch", unresolved_bound),
            patch(f"{__name__}.lanes_with_relu_candidates",
                  side_effect=lambda candidate, *_: torch.zeros(candidate.batch_size, dtype=torch.bool)),
        ):
            terminal_sat = verify_bab_batched(
                falsified_net, DualSolver, replace(terminal_config, terminal_lp_enabled=True),
                max_batch_size=2, dual_config=DualConfig(n_iters=0), trace=falsified_trace,
            )
        assert terminal_sat.status == VerifyStatus.FALSIFIED
        assert terminal_sat.counterexample is not None
        assert terminal_sat.metadata["resolved_by"] == "terminal_lp"
        assert terminal_sat.metadata["iterations"] == len(falsified_trace) == 1
        assert falsified_trace[0]["falsified_lane"] == terminal_sat.metadata["lane"] == 0
        deadline_clock = [0.0]

        def expired_terminal(*args: Any, **kwargs: Any) -> Any:
            """Expire at the terminal boundary without relying on elapsed time."""
            assert kwargs["deadline"] == 10.
            kwargs["deadline"] = time.monotonic() - 1
            result = solve_terminal_batch(*args, **kwargs)
            deadline_clock[0] = 10.
            return result

        with (
            patch(f"{__name__}._monotonic", lambda: deadline_clock[0]),
            patch(f"{__name__}._solve_dual_batch", unresolved_bound),
            patch(f"{__name__}.lanes_with_relu_candidates",
                  side_effect=lambda candidate, *_: torch.zeros(candidate.batch_size, dtype=torch.bool)),
            patch("act.back_end.solver.solver_torchlp.solve_terminal_batch", expired_terminal),
        ):
            terminal_timeout = verify_bab_batched(
                net, DualSolver, replace(terminal_config, terminal_lp_enabled=True),
                max_batch_size=2, time_budget_s=10., dual_config=DualConfig(n_iters=0),
            )
        assert terminal_timeout.status == VerifyStatus.UNKNOWN
        assert terminal_timeout.metadata["terminal_input_fallback_lanes"] == 0
        assert terminal_timeout.metadata["exhausted_budget_time"]
        assert all(reason.endswith(":deadline_exhausted")
                   for reason in terminal_timeout.metadata["terminal_failure_reasons"])

        # Control the clock at solver boundaries, not by sleeping. A root-only
        # deadline must leave the remaining search budget available to children.
        original_solve = _solve_dual_batch
        original_forward = compute_forward_bounds
        for case in (
            "completed", "timeout", "skipped", "pruned", "presplit",
            "main_timeout", "global", "default",
        ):
            clock = [0.0]
            calls: list[tuple[tuple[int, ...], bool, Optional[list[int]]]] = []
            controlled_trace: list[Dict[str, Any]] = []
            controlled_net = net
            if case == "pruned":
                pruned_spec = LAYER_TESTING_SPECS["layer_testing_climb_reuse"]()
                pruned_spec["layers"][-1]["params"].update(
                    c=[[1.], [-1.]], d=[10., .1]
                )
                controlled_net = factory.create_network("pruned_rows", pruned_spec)

            def controlled_solve(**kwargs: Any) -> DualBatchResult:
                """Expire only the requested window at a deterministic boundary."""
                rows = kwargs.get("keep_rows")
                calls.append((
                    tuple(kwargs["batch"].depths.tolist()), kwargs["optimize"],
                    None if rows is None else rows.tolist(),
                ))
                if (case == "timeout" and len(calls) == 1) or (
                    case == "main_timeout" and len(calls) == 2
                ):
                    clock[0] = 2.0
                    raise TimeoutError("controlled root work exhausted")
                result = original_solve(**kwargs)
                if case != "main_timeout":
                    clock[0] = 10.0 if case == "global" else 2.0
                return result

            def controlled_forward(*args: Any, **kwargs: Any) -> Any:
                """Cover root setup consuming its window before presolve starts."""
                result = original_forward(*args, **kwargs)
                if case == "skipped":
                    clock[0] = 2.0
                return result

            with (
                patch(f"{__name__}._monotonic", lambda: clock[0]),
                patch("act.back_end.solver.solver_dual._monotonic", lambda: clock[0]),
                patch(f"{__name__}._solve_dual_batch", controlled_solve),
                patch(f"{__name__}.compute_forward_bounds", controlled_forward),
            ):
                controlled = verify_bab_batched(
                    controlled_net, DualSolver,
                    BaBConfig(
                        solver_tier="dual_alpha_eta", branching_method="babsr",
                        root_bounds_reuse="plain", bounding="depth_bound_blend",
                        max_depth=1, max_nodes=3,
                        presolve_time_fraction=0.0 if case == "default" else .1,
                        presplit_levels=int(case == "presplit"),
                    ),
                    max_batch_size=2, time_budget_s=10,
                    dual_config=DualConfig(n_iters=1), trace=controlled_trace,
                )
            assert controlled.status == VerifyStatus.UNKNOWN, (case, controlled)
            if case == "global":
                assert not controlled_trace and len(calls) == 1
                assert controlled.metadata["exhausted_budget_time"]
                continue
            assert controlled_trace, (case, controlled.metadata, calls)
            assert any(all(depth > 0 for depth in depths) for depths, _, _ in calls), (
                case, calls
            )
            assert not controlled.metadata["exhausted_budget_time"]
            root_calls = [(optimize, rows) for depths, optimize, rows in calls if depths == (0,)]
            if case in ("completed", "presplit"):
                assert root_calls == [(True, None)], (case, calls)
            elif case == "timeout":
                assert root_calls == [(True, None), (False, None)], calls
            elif case == "skipped":
                assert root_calls == [(False, None)], calls
            elif case == "pruned":
                assert root_calls == [(True, None), (False, [1])], calls
                assert controlled.metadata["spec_rows_kept"] == 1
            elif case == "main_timeout":
                assert root_calls == [(True, None), (True, None), (False, None)], calls
            else:
                assert root_calls == [(True, None), (True, None)], calls

        # Root/mixed batches retain the base optimizer policy. Only optimized
        # all-child batches use the override, carried solely by DualConfig.
        bounds = seed_from_input_specs(gather_input_spec_layers(net))
        root = SubproblemBatch.from_bounds(bounds)
        child = SubproblemBatch.from_bounds(bounds, depth=1)
        children = child.concat(child)
        mixed = root.concat(child)
        base_dual = DualConfig(n_iters=3, max_time=7.0)
        for batch, optimize, child_iters, time_cap, expected_iters in (
            (root, True, 2, 5.0, 3),
            (children, True, 2, 5.0, 2),
            (mixed, True, 2, 5.0, 3),
            (children, False, 2, 5.0, 3),
            (children, True, 0, None, 3),
            (children, True, 2, None, 2),
        ):
            with (
                patch(f"{__name__}._monotonic", return_value=0.0),
                patch("act.back_end.solver.solver_dual._monotonic", return_value=0.0),
                patch.object(
                    DualSolver, "solve_spec_batch", autospec=True,
                    side_effect=DualSolver.solve_spec_batch,
                ) as solve_spy,
            ):
                _solve_dual_batch(
                    net=net, assert_layer=get_assert_layer(net),
                    batched_bounds=Bounds(batch.lb, batch.ub),
                    k_actual=batch.batch_size, batch=batch,
                    config=BaBConfig(
                        solver_tier="dual_alpha_eta", child_n_iters=child_iters,
                        eta_only_children=True,
                    ),
                    dual_config=base_dual, optimize=optimize, time_cap=time_cap,
                )
            assert solve_spy.call_count == 1
            kwargs = solve_spy.call_args.kwargs
            assert "n_iters" not in kwargs
            assert kwargs["dual_config"].n_iters == expected_iters
            assert kwargs["dual_config"].max_time == (7.0 if time_cap is None else 5.0)
            assert kwargs["optimize_alpha"] == bool((batch.depths == 0).any().item())
            assert base_dual.n_iters == 3 and base_dual.max_time == 7.0

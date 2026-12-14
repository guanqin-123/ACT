# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Bound a BaB wave without changing frontier ownership or deciding search coverage.

The adapter keeps reusable query state. A BoundWave, including its LP or
dual tensors, belongs to a single attempt and must disappear before an OOM
retry. Only the search controller may accept a witness or commit children.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable

import torch

from act.back_end.bab.child_policy import ChildPolicy, Stage
from act.back_end.bab.frontier_memory import allow_per_class_alpha, allow_warm_state
from act.back_end.bab.node import SubproblemBatch, tensor_storage_bytes
from act.back_end.bab.wave_branching import _neuron_branching_supported
from act.back_end.core import Bounds, Layer, Net
from act.back_end.dual_tf.tf_forward import refresh_bounds
from act.back_end.layer_schema import LayerKind
from act.back_end.solver.solver_base import BatchLPSolution, Solver, SolveStatus
from act.back_end.solver.solver_dual import (
    DualBatchResult, DualSolver, RelationTerm, _alpha_tree_leaves, broadcast_bounds_dict,
    expand_bounds_dict,
)
from act.back_end.verifier import setup_and_solve_batch
from act.config.config import BaBConfig, DualConfig, VALID_SOLVER_TIERS
from act.front_end.specs import OutKind, OutputSpec

if TYPE_CHECKING:
    from act.back_end.bab.climb import ClimbSession
    from act.back_end.bab.frontier_memory import FrontierMemoryPlanner
    from act.back_end.bab.phase_cuts import PhaseCuts
    from act.back_end.bab.root_presolve import SearchBudget
    from act.back_end.bab.wave_transaction import WaveTransaction
    from act.pipeline.verification.llm_probe import RoundPolicy


def reuse_root_bounds(
    net: Net, batch: SubproblemBatch, batched_bounds: Bounds, root_bounds_dict: dict[int, Bounds],
    k_actual: int, config: BaBConfig, dual_config: DualConfig, solver: DualSolver,
    round_policy: RoundPolicy | None,
) -> tuple[dict[int, Bounds], dict[int, Bounds]]:
    """Keep unconditional references separate from each lane's split refinements."""
    shared_root = config.root_bounds_reuse == "plain" and all(
        bounds.lb.dim() >= 2 and bounds.lb.shape[0] == 1 for bounds in root_bounds_dict.values()
    )
    bounds_dict = (
        broadcast_bounds_dict(root_bounds_dict, k_actual) if shared_root
        else expand_bounds_dict(root_bounds_dict, k_actual)
    )
    lane_box = Bounds(batched_bounds.lb, batched_bounds.ub)
    for layer in net.layers:
        kind = layer.kind.upper() if isinstance(layer.kind, str) else layer.kind
        if (
            kind in (LayerKind.INPUT.value, LayerKind.INPUT_SPEC.value)
            and layer.id in bounds_dict
        ):
            bounds_dict[layer.id] = lane_box
    base_reference_bounds = bounds_dict
    if config.root_bounds_reuse in ("split_refresh", "split_refresh_linear") and batch.split_signs:
        refreshed = refresh_bounds(
            net, bounds_dict, batch.split_signs,
            linear=config.root_bounds_reuse == "split_refresh_linear",
            support_refinement=config.climb_lin_support_refinement,
            rows_cap=config.per_subproblem_refine_rows_cap,
            forward_lin_max_perturbed=dual_config.forward_lin_max_perturbed,
        )
        bounds_dict = refreshed.bounds
        refine_mode = config.per_subproblem_refine
        refine_rows_cap = config.per_subproblem_refine_rows_cap
        refine_iters = config.per_subproblem_refine_iters
        if round_policy is not None:
            if round_policy.refine_mode is not None:
                refine_mode = round_policy.refine_mode
            if round_policy.refine_rows_cap is not None:
                refine_rows_cap = round_policy.refine_rows_cap
            if round_policy.refine_iters is not None:
                refine_iters = round_policy.refine_iters
        if refine_mode != "none":
            bounds_dict = solver.refine_intermediate_bounds_batched(
                net,
                bounds_dict,
                split_signs=batch.split_signs,
                mode=refine_mode,
                rows_cap=refine_rows_cap,
                optimize_iters=refine_iters,
                max_tensor_mib=config.intermediate_refine_max_tensor_mib,
            )
    return bounds_dict, base_reference_bounds


def output_spec(assert_layer: Layer, batched_bounds: Bounds) -> OutputSpec:
    """Gather a single unbatched property before selecting per-lane rows."""
    out_kind = assert_layer.params["kind"]
    if not isinstance(out_kind, str):
        raise TypeError(
            f"ASSERT kind must be str, got {type(out_kind).__name__}"
        )
    out_kind = OutKind(out_kind)
    fields = OutputSpec(kind=out_kind)._gather_rows(
        rows=None,
        batch_size=1,
        device=batched_bounds.lb.device,
        dtype=batched_bounds.lb.dtype,
        shared_ndim={},
        source=assert_layer.params,
        source_batch_size=1,
        drop_singleton_batch=True,
    )
    return OutputSpec(
        kind=out_kind,
        y_true=fields.get("y_true"),
        margin=fields.get("margin"),
        c=fields.get("c"),
        d=fields.get("d"),
        strict=fields.get("strict"),
        lb=fields.get("lb"),
        ub=fields.get("ub"),
    )


def limit_alpha_layout(
    net: Net, assert_layer: Layer, batched_bounds: Bounds, k_actual: int,
    keep_rows: torch.Tensor | None, capped_dual_config: DualConfig,
) -> DualConfig:
    """Share slopes when a per-class allocation would exceed the budget."""
    if capped_dual_config.per_class_alpha:
        m_specs = int(keep_rows.shape[-1]) if keep_rows is not None else int(assert_layer.params["M"])
        relu_width = sum(len(layer.out_vars) for layer in net.layers if layer.kind == LayerKind.RELU)
        estimated_alpha = k_actual * m_specs * relu_width * batched_bounds.lb.element_size()
        if not allow_per_class_alpha(estimated_alpha):
            capped_dual_config = replace(capped_dual_config, per_class_alpha=False)
    return capped_dual_config


def save_warm_state(
    batch: SubproblemBatch, result: DualBatchResult, *, eta_enabled: bool,
    relations: RelationTerm | None, memory_planner: FrontierMemoryPlanner | None,
    memory_enabled: bool, k_actual: int, per_class_alpha: bool, retain_root_alpha: bool,
) -> DualBatchResult:
    """Drop lane state under memory pressure while preserving requested root slopes."""
    batch.incremental_alpha = result.alpha_state
    assert batch.warm_state_present is not None
    batch.warm_state_present.fill_(result.alpha_state is not None)
    if eta_enabled:
        batch.incremental_eta = result.eta_state
    if relations is not None:
        batch.incremental_lambda = result.lambda_state
    if memory_planner is not None:
        layout = "per_row" if per_class_alpha else "shared"
        memory_planner.alpha_waves[layout] += 1
    if memory_enabled and not allow_warm_state(
        tensor_storage_bytes((
            *_alpha_tree_leaves(batch.incremental_alpha),
            *_alpha_tree_leaves(batch.incremental_eta),
            *(() if batch.incremental_lambda is None else (batch.incremental_lambda,)),
        )), k_actual,
    ):
        batch.incremental_alpha = batch.incremental_eta = batch.incremental_lambda = None
        batch.warm_state_present.fill_(False)
        # The presolve has one read-only consumer per query, independent
        # of the optimizer state carried through the frontier. Dropping
        # lane state must not replace its optimized slopes by chords.
        result = replace(result, alpha_state=result.alpha_state if retain_root_alpha else None,
                         eta_state=None, lambda_state=None)
        if memory_planner is not None:
            memory_planner.warm_drop_count += 1
    return result


@dataclass
class BoundWave:
    """Ephemeral solve outputs. Keep these out of the memory-recovery checkpoint."""

    batch: SubproblemBatch
    solution: BatchLPSolution
    dual: DualBatchResult | None
    lower_bound: torch.Tensor
    bounds: dict[int, Bounds] | None
    sensitivities: dict[int, torch.Tensor] | None
    witness: torch.Tensor | None
    stage: Stage | None
    start_bytes: int
    pruned: int
    branched: int = 0


@dataclass
class WaveBounder:
    """Reuse the query's root state, keeping temporary solve outputs on the stack."""

    net: Net
    assert_layer: Layer
    config: BaBConfig
    dual_config: DualConfig
    budget: SearchBudget
    solver_factory: Callable[[], Solver]
    solve_dual: Callable[..., DualBatchResult]
    input_shape: tuple[int, ...]
    policy: ChildPolicy
    climb: ClimbSession | None
    spec_keep_rows: torch.Tensor | None
    node_root_fwd: dict[int, Bounds] | None
    presolve: DualBatchResult | None
    phase_cuts: PhaseCuts | None
    relations: RelationTerm | None
    profile: dict[str, Any]

    def inputs(self, batch: SubproblemBatch) -> Bounds:
        """Restore the network's input axes, including scalar inputs for terminal LPs."""
        shape = (batch.batch_size, *self.input_shape)
        return Bounds(batch.lb.reshape(shape), batch.ub.reshape(shape))

    def complement(self, candidate: SubproblemBatch, cap: float) -> DualBatchResult:
        """CLIMB owns the complement budget and the search accounts for its cost."""
        assert self.climb is not None
        return self.solve_dual(
            net=self.net, assert_layer=self.assert_layer, batched_bounds=self.inputs(candidate),
            k_actual=candidate.batch_size, batch=candidate, config=self.config,
            dual_config=self.dual_config, optimize=True, keep_rows=self.spec_keep_rows,
            root_bounds_dict=self.node_root_fwd, time_cap=cap, climb_metrics=self.climb.metrics,
            relations=self.relations,
        )

    def _dual(
        self, batch: SubproblemBatch, bounds: Bounds, planner: FrontierMemoryPlanner,
        round_policy: RoundPolicy | None,
    ) -> tuple[DualBatchResult | None, Stage | None]:
        """Spend the root optimization window once, falling back to a fixed solve."""
        k = batch.batch_size
        has_root = bool((batch.depths == 0).any().item())
        can_optimize = self.config.solver_tier != "dual"
        stage = self.policy.select(
            k, has_root=has_root,
            split=bool(batch.split_signs) and _neuron_branching_supported(self.config),
        )
        wave_config, fixed = self.policy.bounds.settings(
            stage, self.config, self.dual_config,
            batch.spec_rows if batch.spec_rows is not None else self.spec_keep_rows, k,
        )
        if has_root and self.presolve is not None and self.budget.root_time_cap() <= 0.0:
            return self.presolve, stage
        # Only the root gets a fixed retry after the optimization window closes.
        modes = (True, False) if has_root and can_optimize else (can_optimize,)
        for optimize in modes:
            cap = self.budget.root_time_cap() if has_root and optimize else self.budget.remaining()
            if cap <= 0.:
                continue
            try:
                result = self.solve_dual(
                    net=self.net, assert_layer=self.assert_layer, batched_bounds=bounds,
                    k_actual=k, batch=batch, config=wave_config, dual_config=self.dual_config,
                    fixed_slopes=fixed, phase_cache=self.phase_cuts if self.config.multi_bounds else None,
                    optimize=optimize, keep_rows=self.spec_keep_rows, root_bounds_dict=self.node_root_fwd,
                    round_policy=round_policy, time_cap=cap, memory_planner=planner,
                    climb_metrics=self.climb.metrics if self.climb is not None else None,
                    relations=self.relations,
                )
            except TimeoutError:
                continue
            return result, stage
        return None, stage

    def solve(
        self, wave: WaveTransaction, batch: SubproblemBatch, round_policy: RoundPolicy | None,
    ) -> BoundWave | None:
        """Solve one wave and inherit its parent bounds. A timeout leaves every lane open."""
        run, k = wave.run, wave.k_actual
        start = self.budget.now() if self.config.profile_search else 0.
        if self.climb is not None:
            held = run.wave_blocks.held_rows if run.wave_blocks is not None else 0
            self.climb.after_pop(len(run.pool) + k + held)

        # The main bound solver expects scalar features as [lanes, 1].
        input_box = self.inputs(batch) if self.input_shape else Bounds(batch.lb, batch.ub)
        start_bytes = run.planner.begin_bound()
        tier = self.config.solver_tier
        dual = stage = bounds = sensitivities = witness = None
        if tier == "lp":
            solution = setup_and_solve_batch(self.net, input_box, self.solver_factory(), timelimit=None)
        elif tier in ("dual", "dual_alpha", "dual_alpha_eta"):
            dual, stage = self._dual(batch, input_box, run.planner, round_policy)
            self.presolve = None
            if dual is None:
                return None
            solution = dual.lane_solution()
            bounds = dual.intermediate_bounds()
            sensitivities = dual.neuron_sensitivities()
            witness = dual.lane_witness_inputs()
        else:
            raise ValueError(f"Unknown solver_tier={tier!r}. Valid: {VALID_SOLVER_TIERS}.")

        if self.climb is not None:
            self.climb.after_main_bound(k)
        pruned = sum(1 for status in solution.statuses if status == SolveStatus.UNSAT)
        if stage is not None:
            self.policy.observe(stage, k, pruned)
        if self.config.profile_search:
            self.profile["bound_s"] += self.budget.now() - start
            self.profile["bounded"] += k
            self.profile["pruned"] += pruned

        lower = (-solution.max_viol).detach()
        if batch.lower_bound is not None:
            # A parent's bound remains valid on the child, even if
            # re-optimization with the child's own slopes did worse.
            lower = torch.maximum(lower, batch.lower_bound.to(lower.device))
        return BoundWave(batch, solution, dual, lower, bounds, sensitivities, witness,
                         stage, start_bytes, pruned)

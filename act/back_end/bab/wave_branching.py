# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Map unresolved BaB lanes to input or activation children before queue mutation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, cast

import torch

from act.back_end.bab.branching.branching import (
    BranchingStrategy, SplitDecision, _assert_witness_residual_decision_unstable,
    witness_relu_preactivations,
)
from act.back_end.bab.branching.filtered import ProbeParents, ProbePolicy, filtered_choices
from act.back_end.bab.branching.multi_split import (
    _multi_split_from_decision, enumerate_unstable_candidates, gain_tested_decision,
    groups_to_tensors,
)
from act.back_end.bab.node import SubproblemBatch, slice_branching_state, split_neurons
from act.back_end.bab.root_presolve import SearchBudget
from act.back_end.bab.wave_transaction import SearchFrontier, SplitChildren
from act.back_end.core import Bounds, Layer, Net
from act.back_end.solver.solver_dual import DualBatchResult
from act.config.config import BaBConfig, DualConfig, NEURON_BRANCHING_METHODS
from act.front_end.specs import OutKind

if TYPE_CHECKING:
    from act.pipeline.verification.llm_probe import LLMProbe, RoundPolicy

log = logging.getLogger(__name__)


def _gain_probe_count(parents: int, capacity: int) -> int:
    """A measured comparison needs both children of at least two choices."""
    candidates = min(3, capacity // (2 * max(1, parents)))
    return candidates if candidates >= 2 else 0


def _neuron_branching_supported(config: BaBConfig) -> bool:
    return (
        config.branching_method in NEURON_BRANCHING_METHODS
        and config.solver_tier in ("dual_alpha", "dual_alpha_eta")
    )


def _witness_residual_branching_active(config: BaBConfig) -> bool:
    return config.branching_method == "witness_residual"


def _keep_branch_lanes(
    branch_batch: SubproblemBatch,
    bounds_dict: Optional[Dict[int, Bounds]],
    nu_per_layer: Optional[Dict[int, torch.Tensor]],
    witness_preact: Optional[Dict[int, torch.Tensor]],
    keep: torch.Tensor,
) -> tuple[
    SubproblemBatch,
    Optional[Dict[int, Bounds]],
    Optional[Dict[int, torch.Tensor]],
    Optional[Dict[int, torch.Tensor]],
]:
    """Apply one lane selector to branch state, including spec-packed sensitivities."""
    kept_idx = torch.where(keep.to(branch_batch.lb.device))[0]
    bounds_out, nu_out = slice_branching_state(
        bounds_dict, nu_per_layer, kept_idx, branch_batch.batch_size
    )
    witness_out = (
        None
        if witness_preact is None
        else {
            lid: tensor.index_select(0, kept_idx.to(tensor.device))
            for lid, tensor in witness_preact.items()
        }
    )
    return branch_batch.select(kept_idx), bounds_out, nu_out, witness_out


def _assert_multi_split_invariants(
    stats: Dict[str, int], active_k: Optional[int] = None
) -> None:
    requested = stats["multi_split_k_requested"]
    used = stats["multi_split_k_used"]
    waves = stats["multi_split_wave_count"]
    clamped = stats["multi_split_clamped_wave_count"]
    starved = stats["multi_split_lane_starved_count"]
    counters_ok = waves >= 0 and clamped >= 0 and 0 <= starved <= waves
    metadata_ok = (waves == 0 and used == 1) or (
        waves > 0 and 2 <= used <= requested
    )
    active_ok = active_k is None or 1 <= active_k <= requested
    assert requested >= 1 and counters_ok and metadata_ok and active_ok, (
        "MULTI-SPLIT invariant violated: split depth or wave counters are inconsistent "
        f"(k_requested={requested}, k_used={used}, active_k={active_k}, "
        f"waves={waves}, clamped_waves={clamped}, starved_waves={starved})"
    )



@dataclass
class BranchPlan:
    """A strategy and its per-query counters persist independently of solver results."""

    net: Net
    config: BaBConfig
    dual_config: DualConfig
    assert_layer: Layer
    budget: SearchBudget
    brancher: BranchingStrategy
    probe_policy: ProbePolicy | None
    solve_dual: Callable[..., DualBatchResult]
    relu_candidates: Callable[..., torch.Tensor]
    multi_split_stats: dict[str, int]
    probes: dict[str, int]
    ramp_split_active: bool
    llm_probe: LLMProbe | None
    last_input_widths: list[float] | None = None


@dataclass
class BranchWave:
    """Map this solve's rows to children without committing them to the frontier."""

    plan: BranchPlan
    run: SearchFrontier
    profile: dict[str, Any]
    input_shape: tuple[int, ...]
    spec_keep_rows: torch.Tensor | None
    node_root_fwd: dict[int, Bounds] | None
    dual_solve_result: DualBatchResult | None
    wave_policy: RoundPolicy | None
    wave_index: int
    remaining_nodes: int
    elapsed: float
    split_used: int | None = None

    def _retire_lanes(
        self,
        keep: torch.Tensor,
        branch_batch: SubproblemBatch,
        bounds_dict: Optional[Dict[int, Bounds]],
        nu_per_layer: Optional[Dict[int, torch.Tensor]],
        witness_preact: Optional[Dict[int, torch.Tensor]],
    ) -> tuple[
        Optional[SubproblemBatch],
        Optional[Dict[int, Bounds]],
        Optional[Dict[int, torch.Tensor]],
        Optional[Dict[int, torch.Tensor]],
    ]:
        """Retire unresolved CLIMB lanes without interpreting them as proofs."""
        climb = self.run.climb
        assert climb is not None
        retired = int((~keep).sum().item())
        if retired == 0:
            return branch_batch, bounds_dict, nu_per_layer, witness_preact
        climb.retire_lanes_without_relu_candidate(retired)
        self.run.retired.any_retired_no_relu_candidate = True
        if not bool(keep.any().item()):
            return None, None, None, None
        return _keep_branch_lanes(
            branch_batch, bounds_dict, nu_per_layer, witness_preact, keep
        )

    def _joint_split(
        self, branch_batch: SubproblemBatch, bd_branch: dict[int, Bounds] | None,
        nu_branch: dict[int, torch.Tensor] | None,
    ) -> SplitChildren | None:
        """Try an advised or adaptive group before scoring individual splits."""
        net, config, climb = self.plan.net, self.plan.config, self.run.climb
        effective_batch, multi_split_stats = self.run.effective_batch, self.plan.multi_split_stats
        llm_probe, policy = self.plan.llm_probe, self.wave_policy
        if llm_probe is not None or policy is not None:
            from act.pipeline.verification import llm_probe as _llm
        multi = None
        multi_k = 1 if config.branching_method == "kfsb" else int(config.multi_split_levels)
        if (config.branching_method != "kfsb" and self.plan.ramp_split_active
                and branch_batch.batch_size < config.ramp_split_lanes):
            multi_k = max(multi_k, int(config.ramp_split_levels))
            multi_split_stats["multi_split_k_requested"] = max(
                multi_split_stats["multi_split_k_requested"], multi_k,
            )
        if llm_probe is not None and llm_probe.wants_neuron:
            # A positive top-k truncates after scoring. With no top-k, the
            # candidate budget can bypass advice before scoring.
            _neuron_topk = int(config.llm_probe_neuron_topk)
            _cand_dicts = enumerate_unstable_candidates(
                branch_batch, bd_branch, nu_branch,
                limit=None if _neuron_topk > 0
                else config.llm_probe_max_candidates_total,
            )
            if _cand_dicts:
                _ngroups = llm_probe.advise_neuron_groups(_llm.build_frontier_stats(
                    wave_index=self.wave_index,
                    pool_size=len(self.run.pool),
                    effective_batch=effective_batch,
                    remaining_nodes=self.remaining_nodes,
                    elapsed_s=self.elapsed,
                    branch_batch_size=branch_batch.batch_size,
                    candidates=[_llm.CandidateSummary(**_d) for _d in _cand_dicts],
                ))
                if _ngroups is not None:
                    _tl, _tn, _keff = groups_to_tensors(_ngroups, branch_batch)
                    if _tl is not None and _tn is not None:
                        multi = split_neurons(branch_batch, net, _tl, _tn, _keff)
                        self.split_used = _keff
        # Joint splitting uses BaBSR scores regardless of the single-split policy.
        if multi is None and multi_k > 1:
            # Limit fan-out to one bounding batch. The floor of one preserves
            # ordinary binary branching even when the next wave would overflow.
            k_adaptive = max(
                1,
                min(
                    multi_k,
                    int(math.log2(max(2, effective_batch // max(1, branch_batch.batch_size)))),
                ),
            )
            if policy is not None and policy.split_k is not None:
                k_adaptive = _llm.clip_split_k(
                    policy.split_k,
                    branch_batch_size=branch_batch.batch_size,
                    effective_batch=effective_batch,
                    multi_split_levels=multi_k,
                )
            if k_adaptive < multi_k:
                if multi_split_stats["multi_split_clamped_wave_count"] == 0:
                    log.warning(
                        "joint multi-split clamped: requested k=%d but "
                        "effective_batch=%d / branch lanes=%d allows only "
                        "k=%d (needs effective_batch >= %d for k=%d); "
                        "raise --bab-max-batch-size to lift this",
                        multi_k, effective_batch, branch_batch.batch_size,
                        k_adaptive, branch_batch.batch_size * (2 ** multi_k),
                        multi_k,
                    )
                multi_split_stats["multi_split_clamped_wave_count"] += 1
            self.split_used = k_adaptive
            if k_adaptive > 1:
                multi = _multi_split_from_decision(
                    branch_batch, net, bd_branch, nu_branch, k_adaptive,
                    steer=climb.steer_scores if climb is not None and config.climb_steer else None,
                )
                if multi is not None:
                    multi_split_stats["multi_split_wave_count"] += 1
                    multi_split_stats["multi_split_k_used"] = k_adaptive
                    if multi[0].batch_size != branch_batch.batch_size * (2 ** k_adaptive):
                        multi_split_stats["multi_split_lane_starved_count"] += 1
        if multi is None:
            return None
        _assert_multi_split_invariants(multi_split_stats, active_k=self.split_used)
        return SplitChildren(branch_batch, *multi)

    def _single_split(
        self, branch_batch: SubproblemBatch, full_branch_idx: torch.Tensor,
        bd_branch: dict[int, Bounds] | None, nu_branch: dict[int, torch.Tensor] | None,
        witness_preact_branch: dict[int, torch.Tensor] | None,
    ) -> SplitChildren | None:
        """Preserve lane identity across gain probes, filtered choices and retirement."""
        config, dual_config, net = self.plan.config, self.plan.dual_config, self.plan.net
        assert_layer, input_shape = self.plan.assert_layer, self.input_shape
        brancher, climb, probe_policy = self.plan.brancher, self.run.climb, self.plan.probe_policy
        planner, pool, effective_batch = self.run.planner, self.run.pool, self.run.effective_batch
        node_root_fwd, spec_keep_rows = self.node_root_fwd, self.spec_keep_rows
        dual_solve_result, probes = self.dual_solve_result, self.plan.probes
        slab_pool, progress_emitter = self.run.slab_pool, self.run.progress_emitter
        probe_proofs = None
        decision = None
        if climb is not None and config.branching_method == "gain":
            branch_batch, bd_branch, nu_branch, witness_preact_branch = self._retire_lanes(
                self.plan.relu_candidates(branch_batch, bd_branch, nu_branch),
                branch_batch, bd_branch, nu_branch, witness_preact_branch,
            )
        gain_candidates = 0
        if (branch_batch is not None and config.branching_method == "gain"
                and self.plan.budget.remaining() > 0):
            gain_candidates = 3
            if planner.active:
                # Each candidate used to materialize two more
                # copies of every layer, even at batch size one.
                free_rows = planner.snapshot(pool).available // planner.lane_bytes
                gain_candidates = _gain_probe_count(
                    branch_batch.batch_size, min(effective_batch, free_rows),
                )
        if branch_batch is not None and gain_candidates:
            decision = gain_tested_decision(
                branch_batch,
                net,
                assert_layer,
                config,
                dual_config,
                spec_keep_rows,
                node_root_fwd,
                bd_branch,
                nu_branch,
                input_shape,
                solve_dual=self.plan.solve_dual, n_candidates=gain_candidates,
                steer=climb.steer_scores if climb is not None and config.climb_steer else None,
            )
        if branch_batch is not None and decision is None:
            extra_branch_kwargs = (
                {"witness_preact_per_layer": witness_preact_branch}
                if _witness_residual_branching_active(config)
                else {}
            )
            scores = cast(Any, brancher).compute_scores(
                branch_batch,
                net,
                bounds_dict=bd_branch,
                nu_per_layer=nu_branch,
                **extra_branch_kwargs,
            )
            if climb is not None:
                scores = climb.steer_scores(scores)
            if probe_policy is not None and dual_solve_result is not None:
                probe_rows = max(4 * len(branch_batch), effective_batch)
                if planner.active:
                    probe_rows = min(
                        probe_rows, planner.snapshot(pool).available // planner.lane_bytes,
                    )
                choices = filtered_choices(
                    net, ProbeParents(
                        branch_batch, dual_solve_result, full_branch_idx,
                        OutKind(assert_layer.params["kind"]),
                    ), scores, probe_policy, row_cap=probe_rows,
                    deadline=self.plan.budget.deadline,
                )
                if choices is not None:
                    if climb is None:
                        if bool(choices.valid.all()):
                            probe_proofs = choices.proofs
                            decision = SplitDecision(
                                kind="neuron", layer_id=choices.layers,
                                neuron_idx=choices.neurons,
                            )
                    else:
                        keep_rows = torch.where(choices.valid)[0]
                        retired = len(branch_batch) - keep_rows.numel()
                        if retired:
                            self.run.retired.any_retired_no_relu_candidate = True
                            climb.retire_lanes_without_relu_candidate(retired)
                            branch_batch = branch_batch.select(keep_rows) if keep_rows.numel() else None
                        decision = SplitDecision(
                            kind="neuron", layer_id=choices.layers[keep_rows],
                            neuron_idx=choices.neurons[keep_rows],
                        )
            if decision is None:
                decision = cast(SplitDecision, cast(Any, brancher).select(scores))
            if climb is not None and decision.lane_mask is not None:
                branch_batch, bd_branch, nu_branch, witness_preact_branch = self._retire_lanes(
                    decision.lane_mask,
                    branch_batch, bd_branch, nu_branch, witness_preact_branch,
                )
            if branch_batch is not None and _witness_residual_branching_active(config):
                _assert_witness_residual_decision_unstable(
                    decision, bd_branch
                )
        if branch_batch is None or decision is None:
            return None
        phases = None
        if decision.kind == "input_axis":
            decision.fanout = max(2, int(config.input_split_fanout))
        slab = slab_pool.slab if slab_pool is not None else None
        if slab is not None and decision.kind == "neuron" and progress_emitter is None:
            assert decision.layer_id is not None and decision.neuron_idx is not None
            layers = decision.layer_id.reshape(-1, 1).expand(len(branch_batch), 1)
            neurons = decision.neuron_idx.reshape(-1, 1).expand(len(branch_batch), 1)
            children, parent_index, phases = slab.split_neurons(branch_batch, layers, neurons)
        else:
            children, parent_index = decision.apply(branch_batch, net)
            if probe_proofs is not None:
                from act.back_end.bab.row_climb import restrict_children
                children, parent_index = restrict_children(
                    net, children, parent_index, probe_proofs, probes)
        return SplitChildren(branch_batch, children, parent_index, phases)

    def _input_split(self, branch_batch: SubproblemBatch, branch_idx: torch.Tensor,
                     width_scores: torch.Tensor | None) -> SplitChildren:
        """Keep the selected axis for any lane where an advised split would stall."""
        brancher, net, policy = self.plan.brancher, self.plan.net, self.wave_policy
        scores = (width_scores.index_select(0, branch_idx) if width_scores is not None
                  else brancher.compute_scores(branch_batch, net))
        legacy_decision = cast(Any, brancher).select(scores)
        if isinstance(legacy_decision, SplitDecision):
            decision = legacy_decision
            split_dims = decision.input_axes(branch_batch)
        else:
            split_dims = torch.as_tensor(
                legacy_decision,
                device=branch_batch.lb.device,
                dtype=torch.long,
            ).reshape(-1)
            decision = SplitDecision(
                kind="input_axis",
                input_axis=split_dims,
                fanout=max(2, int(self.plan.config.input_split_fanout)),
            )
        widths = branch_batch.widths()
        self.plan.last_input_widths = (
            widths.mean(dim=0).tolist() if widths.shape[1] <= 32 else None
        )
        if policy is not None and policy.input_split_dim is not None:
            # LLM-advised input dimension (already range-clipped). Lanes where
            # the advised dim has zero width keep the brancher's choice:
            # splitting a zero-width dim yields identical children (livelock).
            advised = torch.full_like(split_dims, int(policy.input_split_dim))
            has_width = widths.gather(1, advised.unsqueeze(1)).squeeze(1) > 0
            if width_scores is not None:
                has_width &= torch.isfinite(scores.gather(1, advised.unsqueeze(1)).squeeze(1))
            split_dims = torch.where(has_width, advised, split_dims)
        decision.input_axis = split_dims
        if policy is not None and policy.input_split_fanout is not None:
            decision.fanout = int(policy.input_split_fanout)
        children, parent_index = decision.apply(branch_batch, net)
        return SplitChildren(branch_batch, children, parent_index)

    def split(
        self, unresolved: SubproblemBatch, unresolved_idx: torch.Tensor, k_actual: int,
        bounds_dict_for_branching: dict[int, Bounds] | None,
        nu_per_layer_for_branching: dict[int, torch.Tensor] | None,
        witness_input_for_branching: torch.Tensor | None,
    ) -> SplitChildren | None:
        """Filter depth and unsplittable inputs before aligning solver rows to parents."""
        net, config, dual_config = self.plan.net, self.plan.config, self.plan.dual_config
        brancher, progress_emitter = self.plan.brancher, self.run.progress_emitter
        neuron_branching_supported = _neuron_branching_supported(config)
        input_shape = self.input_shape
        branch_mask = unresolved.depths < int(config.max_depth)
        if bool((~branch_mask).any().item()):
            self.run.retired.dropped_max_depth_nodes += int((~branch_mask).sum().item())
            if progress_emitter is not None:
                progress_emitter.mark_outcome(
                    unresolved.select(torch.where(~branch_mask)[0]), "retired_max_depth",
                )
        width_scores = None
        if config.branching_method == "width" and not neuron_branching_supported:
            width_scores = brancher.compute_scores(unresolved, net)
            assert isinstance(width_scores, torch.Tensor)
            blocked = branch_mask & ~torch.isfinite(width_scores).any(dim=1)
            if bool(blocked.any().item()):
                # A retired lane is still unresolved. Keep a proof veto
                # even if all other lanes subsequently certify.
                self.run.retired.unsplittable_inputs += int(blocked.sum().item())
                if progress_emitter is not None:
                    progress_emitter.mark_outcome(
                        unresolved.select(torch.where(blocked)[0]), "retired_input_unsplittable",
                    )
                branch_mask = branch_mask & ~blocked
        branch_idx = torch.where(branch_mask)[0]
        if not branch_idx.numel():
            return None
        branch_start = self.plan.budget.now() if config.profile_search else 0.
        branch_batch = unresolved.select(branch_idx)
        if neuron_branching_supported:
            full_branch_idx = unresolved_idx.index_select(
                0, branch_idx.to(unresolved_idx.device)
            )
            bd_branch, nu_branch = slice_branching_state(
                bounds_dict_for_branching,
                nu_per_layer_for_branching,
                full_branch_idx,
                k_actual,
            )
            witness_preact_branch: Optional[Dict[int, torch.Tensor]] = None
            if _witness_residual_branching_active(config) and witness_input_for_branching is not None:
                witness_branch = witness_input_for_branching.index_select(
                    0,
                    full_branch_idx.to(witness_input_for_branching.device),
                )
                witness_preact_branch = witness_relu_preactivations(
                    net,
                    witness_branch,
                    input_shape,
                    dual_config,
                )
            result = self._joint_split(branch_batch, bd_branch, nu_branch)
            if result is None:
                result = self._single_split(
                    branch_batch, full_branch_idx, bd_branch, nu_branch, witness_preact_branch,
                )
        else:
            result = self._input_split(branch_batch, branch_idx, width_scores)
        if config.profile_search:
            self.profile["branch_s"] += self.plan.budget.now() - branch_start
        return result

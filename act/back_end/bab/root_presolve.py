# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Root screening and row selection before a BaB frontier exists."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from act.back_end.bab.branching.multi_split import presplit_root
from act.back_end.bab.child_policy import ChildPolicy
from act.back_end.bab.climb import ClimbSession
from act.back_end.bab.node import SubproblemBatch, _shared_box, spec_row_lanes
from act.back_end.core import Bounds, Layer, Net, get_topo_order
from act.back_end.layer_schema import LayerKind
from act.back_end.solver.solver_base import SolveStatus
from act.back_end.solver.solver_dual import (
    DualBatchResult, DualSolver, RelationTerm, _alpha_tree_select_spec_rows,
    unproven_spec_rows,
)
from act.back_end.verifier import has_batchnorm_decomposition, replay_batchnorm
from act.config.config import BaBConfig, DualConfig
from act.front_end.specs import OutKind, OutputSpec
from act.util.counterexample import validate_counterexamples
from act.util.stats import VerifyResult, VerifyStatus

if TYPE_CHECKING:
    from act.back_end.bab.phase_cuts import PhaseCuts
    from act.back_end.bab.root_replay import ReplayedRoot
    from act.back_end.bab.row_climb import RowClimb
    from act.pipeline.gui.bab_gui import BaBProgressEmitter


@dataclass(frozen=True)
class SearchBudget:
    """One clock for the presolve window, all search waves and terminal LPs."""

    now: Callable[[], float]
    start: float
    seconds: float
    root_seconds: float

    @property
    def deadline(self) -> float:
        return self.start + self.seconds

    @property
    def root_deadline(self) -> float:
        return self.start + self.root_seconds

    def elapsed(self) -> float:
        return self.now() - self.start

    def remaining(self) -> float:
        return max(0.0, self.seconds - self.elapsed())

    def root_time_cap(self) -> float:
        return max(0.0, min(self.root_seconds - self.elapsed(), self.remaining()))


@dataclass
class PreparedRoot:
    """Only unconditional bounds and surviving assertion rows pass to search."""

    batch: SubproblemBatch
    node_counter: int = 0
    spec_keep_rows: torch.Tensor | None = None
    node_root_fwd: dict[int, Bounds] | None = None
    relations: RelationTerm | None = None
    presolve: DualBatchResult | None = None
    phase_cuts: PhaseCuts | None = None
    substitution_nodes: int = 0
    cut_stats: dict[str, Any] = field(default_factory=dict)
    root_reported: bool = False
    replayed: bool = False
    proof_root: ReplayedRoot | None = None


@dataclass(frozen=True)
class _FixedObjectives:
    """All original TOP1 rows, before any dual optimization."""
    c_rows: torch.Tensor
    thresholds: torch.Tensor
    alpha_state: None = None


def _checked_rows(checked, thresholds):
    """Apply the same strict margin and rounding guard to both replay paths."""
    if (checked.shape != (thresholds.size(1),) or thresholds.size(0) != 1
            or not bool(checked.isfinite().all())):
        raise ValueError("incomplete root replay")
    slack = checked.unsqueeze(0) - thresholds.double()
    scale = torch.maximum(checked.to(thresholds).abs(), thresholds.abs())
    return slack, unproven_spec_rows(slack, OutKind.TOP1_ROBUST, scale).any(dim=0)


def _queue_endpoint(x, target, direction):
    """Convert a proof endpoint to queue precision without shrinking its box."""
    if x.dtype == target.dtype:
        return x.to(target)
    y = x.to(target)
    inward = y.double() > x if direction < 0 else y.double() < x
    return torch.where(inward, torch.nextafter(y, torch.full_like(y, direction)), y)


def _replayed_bounds(template, replay):
    """Return preactivations, with the final assertion on actual logits."""
    result = {}
    for lid, shape in template.items():
        if lid == replay.order[-1]:
            parent, = replay.net.preds[lid]
            box = replay.boxes[parent]
            if replay.net.by_id[parent].kind == LayerKind.RELU:
                box = Bounds(box.lb.relu(), box.ub.relu())
        else:
            box = replay.boxes[lid]
        result[lid] = Bounds(_queue_endpoint(box.lb.reshape_as(shape.lb), shape.lb, -float("inf")),
                             _queue_endpoint(box.ub.reshape_as(shape.ub), shape.ub, float("inf")))
    if not torch.stack([(torch.isfinite(b.lb) & torch.isfinite(b.ub) & (b.lb <= b.ub)).all()
                        for b in result.values()]).all():
        raise ValueError("unrepresentable replayed endpoint")
    return result

def _select_spec_rows(
    state: Optional[Dict[int, torch.Tensor]],
    keep_rows: torch.Tensor,
) -> Optional[Dict[int, torch.Tensor]]:
    """Slice the spec axis of per-layer incremental dual state."""
    if state is None:
        return None
    return {
        lid: tensor.index_select(1, keep_rows.to(tensor.device))
        if tensor.dim() >= 3
        else tensor
        for lid, tensor in state.items()
    }



@dataclass
class RootPresolver:
    """Prepare a root once, stopping on a verdict or unavailable required replay."""

    net: Net
    assert_layer: Layer
    root_bounds: Bounds
    config: BaBConfig
    dual_config: DualConfig
    budget: SearchBudget
    climb: ClimbSession | None
    row_climb: RowClimb | None
    policy: ChildPolicy
    profile: dict[str, Any]
    progress_emitter: BaBProgressEmitter | None
    report_root: Callable[[torch.Tensor], None] | None
    storage_metadata: Callable[[], dict[str, Any]]
    solve_dual: Callable[..., DualBatchResult]
    forward_bounds: Callable[..., tuple]
    candidate_check: Callable[[torch.Tensor], bool] | None = None

    def _phase_search(self):
        """Share candidate rechecks across spatial and strided phase covers."""
        net, root_bounds = self.net, self.root_bounds
        from act.back_end.bab.phase_cover import PhaseSearch
        from act.back_end.verifier import _check_witnesses

        def check_vertices(vertices):
            # Only concrete violations of the original, unsplit input
            # property count. A vertex need not obey the proposal path.
            x = vertices.to(root_bounds.lb).reshape(-1, *root_bounds.lb.shape[1:])
            valid = _check_witnesses(net, x)
            ids = torch.where(valid)[0]
            for idx in ids:
                if self.budget.remaining() <= 0.:
                    break
                candidate = x.index_select(0, idx.view(1))
                if (bool(validate_counterexamples(net, candidate, tolerance=0.).all())
                        and (self.candidate_check is None or self.candidate_check(candidate))):
                    return candidate[0].detach().clone()
            return None

        return PhaseSearch(self.config.max_nodes, self.config.max_depth,
                           check_vertices if self.config.recover_witness else None)

    def _vertex_result(self, search):
        return VerifyResult(VerifyStatus.FALSIFIED, counterexample=search.witness.cpu(),
                            metadata={"nodes": max(1, search.visited),
                                      "resolved_by": "phase_vertex" if search.visited else "root_vertex"})

    def _screen(self, batchnorm_screen: bool, replay_required: bool,
                replay_bn_dag: bool) -> VerifyResult | None:
        """Run specialized checks in order, before the ordinary solver sees the graph."""
        net, config, assert_layer = self.net, self.config, self.assert_layer
        root_bounds, profile, progress_emitter = self.root_bounds, self.profile, self.progress_emitter
        if (not batchnorm_screen and config.substitute and assert_layer.params["kind"] == OutKind.UNSAFE_LINEAR
                and any(layer.kind == LayerKind.AVGPOOL2D for layer in net.layers)):
            from act.back_end.bab.patch_replay import screen_spatial
            search = self._phase_search()
            try:
                passed, stats = screen_spatial(net, root_bounds, self.budget.deadline, search=search)
                if search.witness is not None and self.budget.remaining() > 0.:
                    return self._vertex_result(search)
            except (AssertionError, AttributeError, IndexError, KeyError, RuntimeError, TimeoutError,
                    TypeError, ValueError) as exc:
                return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                    "nodes": max(1, search.visited), "reason": "spatial_replay_unavailable", "detail": str(exc),
                })
            if passed and self.budget.remaining() > 0.:
                return VerifyResult(VerifyStatus.CERTIFIED, metadata={
                    "nodes": max(1, search.visited), "resolved_by": "spatial_replay", **stats,
                })
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                "nodes": max(1, search.visited), "reason": "incomplete_spatial_replay", **stats,
            })

        if replay_required and any(layer.kind == LayerKind.SIGN for layer in net.layers):
            # Sign relaxations are not ReLU proofs. A concrete violation is the
            # only terminal result this path can return.
            if config.recover_witness and self.budget.remaining() > 0.:
                from act.back_end.bab.sign_witness import recover_signs
                try:
                    witness = recover_signs(net, root_bounds, int(assert_layer.params["y_true"]),
                                            self.budget.now() + min(85., self.budget.remaining()),
                                            accept=self.candidate_check)
                except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                    return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                        "nodes": 1, "reason": "sign_recovery_unavailable", "detail": str(exc),
                    })
                if witness is not None and self.budget.remaining() > 0.:
                    return VerifyResult(VerifyStatus.FALSIFIED, counterexample=witness.detach().cpu(),
                                        metadata={"nodes": 1, "resolved_by": "sign_pattern_lp"})
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                "nodes": 1, "reason": "incomplete_sign_replay",
            })
        if batchnorm_screen and not replay_bn_dag:
            # The ordinary solver uses rounded affine constants regardless of
            # substitution policy or assertion kind. Require a separate proof.
            search = self._phase_search()
            try:
                passed, method, checked = replay_batchnorm(
                    net, root_bounds, self.budget.now() + self.budget.remaining(),
                    refine_conv=not config.root_screen_only, phase_search=search,
                )
                if search.witness is not None and self.budget.remaining() > 0.:
                    return self._vertex_result(search)
                if passed and self.budget.remaining() > 0.:
                    return VerifyResult(VerifyStatus.CERTIFIED, metadata={
                        "nodes": max(1, search.visited), "resolved_by": method,
                        "spec_rows_total": len(checked),
                        "spec_rows_kept": 0, **({"root_slack": checked.tolist()} if config.profile_search else {}),
                    })
            except (AssertionError, AttributeError, IndexError, KeyError, OverflowError, RuntimeError,
                    TypeError, ValueError, TimeoutError) as exc:
                return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                    "nodes": max(1, search.visited), "reason": "root_replay_unavailable", "detail": str(exc),
                })

        if config.phase_lp and self.budget.remaining() > 0.:
            from act.back_end.solver.phase_lp import recover_root
            start_lp = self.budget.now()
            lp_stats = {}
            witness = recover_root(net, root_bounds, assert_layer, start_lp + min(18., self.budget.remaining()), lp_stats)
            method = "phase_lp"
            # Candidate LPs never contract the proof domain. When the fixed pattern
            # stalls close to a tie, let selected ReLUs change phase in a new LP.
            if (witness is None and config.pattern_pivot and self.budget.remaining() > .25
                    and min(lp_stats.get("margins", ()) or [float("inf")]) <= .02):
                from act.back_end.solver.pattern_pivot import recover_pattern
                pivot_stats = {}
                witness = recover_pattern(net, root_bounds, assert_layer,
                                          self.budget.now() + min(17., self.budget.remaining()), pivot_stats,
                                          limit=352, branches=18)
                lp_stats["pattern"] = pivot_stats
                method = "pattern_pivot"
            lp_stats["elapsed_s"] = self.budget.now() - start_lp
            profile["phase_lp"] = lp_stats
            if witness is not None and self.budget.remaining() > 0.:
                if progress_emitter is not None:
                    progress_emitter.finish_terminal(wave=0, status=VerifyStatus.FALSIFIED.name,
                        reason=method, frontier_size=0, node_id=None, parent_id=-1, depth=0)
                return VerifyResult(VerifyStatus.FALSIFIED, counterexample=witness.detach().cpu(),
                                    metadata={"nodes": 1, "iterations": 0, "resolved_by": method,
                                              **({"search_profile": profile} if config.profile_search else {})})

        if batchnorm_screen and not replay_bn_dag:
            # Descendant solves use fixed affine coefficients and cannot close
            # the remaining rows of the original BatchNorm independently.
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                "nodes": max(1, search.visited), "reason": "incomplete_batchnorm_replay",
                # Both solver tiers use this same pre-solver certificate. A
                # reduced screen or a witness attempt can still benefit from retry.
                "tier_independent_replay": not (config.root_screen_only or config.phase_lp),
                **({"root_slack": checked.tolist()} if config.profile_search else {}),
            })
        return None

    def _forward(self, *, refine: bool = True) -> dict[int, Bounds] | None:
        """Refinement alone must not freeze the bounds used by input-split children."""
        net, config, dual_config = self.net, self.config, self.dual_config
        root_bounds = self.root_bounds
        presolve_tier = config.solver_tier
        root_fwd: Optional[Dict[int, Bounds]] = None
        refine_mode = config.intermediate_refine
        reuse_mode = config.root_bounds_reuse
        if presolve_tier in ("dual", "dual_alpha", "dual_alpha_eta") and (
            reuse_mode != "none" or refine_mode != "none"
        ):
            from act.back_end.dual_tf.tf_forward import interval_seed
            with interval_seed() if config.interval_root else nullcontext():
                root_fwd, _, _ = self.forward_bounds(
                    net, root_bounds.lb, root_bounds.ub,
                    forward_lin_max_perturbed=dual_config.forward_lin_max_perturbed,
                )
            if refine and refine_mode != "none":
                root_fwd = DualSolver().refine_intermediate_bounds(
                    net,
                    root_fwd,
                    mode=refine_mode,
                    blowup_ratio=config.intermediate_refine_ratio,
                    optimize_iters=config.intermediate_refine_iters,
                    max_tensor_mib=config.intermediate_refine_max_tensor_mib,
                    dual_config=dual_config,
                    time_cap=self.budget.root_time_cap(),
                )
        return root_fwd

    def _initial_batch(self, provenance: bool, neuron_splits: bool) -> PreparedRoot:
        root_bounds, climb = self.root_bounds, self.climb
        node_counter = 0
        root_batch = SubproblemBatch.from_bounds(root_bounds)
        if root_batch.batch_size == 1 and neuron_splits:
            # Neuron splits never change the input box: every row views this one.
            root_batch.lb = _shared_box(root_batch.lb[0], 1)
            root_batch.ub = _shared_box(root_batch.ub[0], 1)
        if climb is not None:
            root_batch.decision_literals = torch.empty((1, 0), dtype=torch.long, device=root_batch.lb.device)
        if provenance:
            n = root_batch.batch_size
            root_batch.node_id = torch.arange(
                node_counter,
                node_counter + n,
                device=root_batch.lb.device,
                dtype=torch.long,
            )
            root_batch.parent_id = torch.full(
                (n,), -1, device=root_batch.lb.device, dtype=torch.long
            )
            node_counter += n
        return PreparedRoot(root_batch, node_counter)

    def _certified(self, state: PreparedRoot, total: int, *, substituted: bool) -> VerifyResult:
        """Finish only after every original objective is closed."""
        batch = state.batch
        reason = "substitution" if substituted else "root_presolve"
        if self.progress_emitter is not None:
            self.progress_emitter.finish_terminal(
                wave=0, status=VerifyStatus.CERTIFIED.name, reason=reason, frontier_size=0,
                node_id=int(batch.node_id[0]) if batch.node_id is not None else None,
                parent_id=-1, depth=0,
            )
        info = dict(nodes=batch.batch_size, iterations=0, pool_remaining=0,
                    spec_rows_total=total, spec_rows_kept=0, resolved_by=reason)
        if substituted or state.substitution_nodes:
            info.update(nodes=state.substitution_nodes, substitution_nodes=state.substitution_nodes,
                        **state.cut_stats)
        elif self.climb is not None:
            info.update(self.climb.metadata())
            info.update(self.storage_metadata())
        if self.config.profile_search:
            info["search_profile"] = self.profile
        return VerifyResult(VerifyStatus.CERTIFIED, metadata=info)

    def _fixed_screen(self, state: PreparedRoot) -> VerifyResult | None:
        """Try fixed chords and a short residual search before optimizing slopes.

        Failure passes the complete assertion to the dual solver. Only the
        unconditional FP64 enclosures may be reused by that second attempt.
        """
        from act.back_end.bab.substitution import prepare_root, prove_rows

        config, net, budget = self.config, self.net, self.budget
        start = budget.now()
        order = get_topo_order(net)
        bounds = {lid: self.root_bounds for lid in order[:2]}
        x = self.root_bounds.lb
        try:
            parent, = net.preds[self.assert_layer.id]
            target = torch.as_tensor(self.assert_layer.params["y_true"], device=x.device)
            spec = OutputSpec(kind=OutKind.TOP1_ROBUST, y_true=target)
            rows = spec.encode_linear(B=1, n_out=len(net.by_id[parent].out_vars),
                                      device=x.device, dtype=x.dtype)
            query = _FixedObjectives(-rows["C"], -rows["thresholds"])
            prepared = prepare_root(net, bounds, query, budget.deadline)
            slack, opened = _checked_rows(prepared[2], query.thresholds)
        except (KeyError, ValueError, TimeoutError, RuntimeError, ArithmeticError) as exc:
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                "nodes": 1, "reason": "root_replay_unavailable", "detail": str(exc),
            })
        state.proof_root = prepared[1]
        keep = torch.where(opened)[0]
        if config.profile_search:
            self.profile.update(root_replay_s=budget.now() - start, root_elapsed_s=budget.elapsed(),
                                root_open_rows=keep.tolist(), reopened_rows=[], root_slack=slack.tolist(),
                                root_thresholds=query.thresholds.tolist(), root_alpha_layers=0)
        if budget.remaining() <= 0:
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={"nodes": 1, "reason": "root_timeout"})
        if not len(keep):
            return self._certified(state, len(opened), substituted=False)
        # Reserve at least half the nodes and most of the time for alpha.
        # Column selection affects search order, never coverage.
        remaining, reports = prove_rows(
            net, bounds, query, keep, budget.now() + .25 * budget.remaining(),
            config.max_nodes // 2, config.profile_search,
            candidates=min(32, config.substitution_candidates), prepared=prepared,
        )
        state.substitution_nodes = sum(r.get("nodes", 0) for r in reports)
        if len(remaining) or budget.remaining() <= 0:
            if config.profile_search:
                self.profile["fixed_screen"] = reports
            return None
        self.profile["substitution"] = reports
        return self._certified(state, len(opened), substituted=True)

    def _solve(self, state: PreparedRoot, replay_required: bool) -> None:
        """A conditional replay can seed relations only after all rows have been rechecked."""
        config, dual_config, net = self.config, self.dual_config, self.net
        assert_layer, root_bounds = self.assert_layer, self.root_bounds
        climb, root_batch = self.climb, state.batch
        presolve_tier = config.solver_tier
        reuse_mode = config.root_bounds_reuse
        # Fixed chords in the independent pass already tighten each unstable
        # preactivation. Reuse their outward-rounded endpoints for the quick
        # dual optimization. Never pass solver-derived hidden boxes into proof.
        root_fwd = self._forward(refine=state.proof_root is None)
        if state.proof_root is not None and root_fwd is not None:
            try:
                root_fwd = _replayed_bounds(root_fwd, state.proof_root)
            except (KeyError, ValueError, RuntimeError) as exc:
                if config.profile_search:
                    self.profile["root_replay_failure"] = str(exc)
                return
        # Per-node bound reuse is governed solely by root_bounds_reuse: root_fwd may
        # exist just for the root presolve/refine above, and passing it to descendant
        # solves would freeze every child's intermediate bounds at root tightness
        # (fatal for input-split BaB, where the whole gain comes from recomputing
        # intermediates on the smaller box).
        node_root_fwd: Optional[Dict[int, Bounds]] = (
            root_fwd if reuse_mode != "none" else None
        )
        relations: Optional[RelationTerm] = None
        if climb is not None and config.climb_relations != "off" and not replay_required:
            # Settled once on the final root bounds, before any row is bounded.
            assert node_root_fwd is not None
            relations = climb.seed_relations(node_root_fwd, dual_config, deadline=self.budget.root_deadline)
        presolve: Optional[DualBatchResult] = None
        if (
            presolve_tier in ("dual", "dual_alpha", "dual_alpha_eta")
            and assert_layer.params.get("kind") != OutKind.UNSAFE_LINEAR
            and self.budget.root_time_cap() > 0.0
        ):
            try:
                presolve = self.solve_dual(
                    net=net,
                    assert_layer=assert_layer,
                    batched_bounds=Bounds(root_bounds.lb, root_bounds.ub),
                    k_actual=root_batch.batch_size,
                    batch=root_batch,
                    config=config,
                    dual_config=dual_config,
                    optimize=presolve_tier in ("dual_alpha", "dual_alpha_eta"),
                    root_bounds_dict=root_fwd,
                    time_cap=self.budget.root_time_cap(),
                    climb_metrics=climb.metrics if climb is not None else None,
                    relations=relations,
                    retain_root_alpha=config.substitute or config.child_policy != "full",
                )
            except TimeoutError:
                presolve = None
        state.node_root_fwd = node_root_fwd
        state.relations = relations
        state.presolve = presolve
        if self.report_root is not None and presolve is not None:
            self.report_root(presolve.lower_bounds)
            state.root_reported = True

    def _compact_rows(self, state: PreparedRoot, keep: torch.Tensor,
                      total_rows: int, presolve_slack: torch.Tensor) -> None:
        """Reindex warm starts, signs and provenance using the same surviving rows."""
        root_batch, node_counter, config = state.batch, state.node_counter, self.config
        if int(keep.numel()) < total_rows:
            state.spec_keep_rows = keep
            root_batch.incremental_alpha = _alpha_tree_select_spec_rows(
                root_batch.incremental_alpha, keep,
            )
            root_batch.incremental_eta = _select_spec_rows(
                root_batch.incremental_eta, keep,
            )
            root_batch.split_signs = _select_spec_rows(
                root_batch.split_signs, keep,
            )
            lam = root_batch.incremental_lambda
            if lam is not None and lam.shape[1] > 1:
                root_batch.incremental_lambda = lam.index_select(1, keep.to(lam.device))
        if config.spec_row_lanes and int(keep.numel()) > 1 and root_batch.batch_size == 1:
            state.spec_keep_rows = keep
            root_id = root_batch.node_id
            root_batch = spec_row_lanes(root_batch, keep)
            if root_batch.lower_bound is not None:
                root_batch.lower_bound = _queue_endpoint(
                    presolve_slack[0].index_select(0, keep.to(presolve_slack.device)),
                    root_batch.lower_bound, -float("inf"),
                )
            if root_id is not None:
                root_batch.parent_id = root_id.expand(root_batch.batch_size).clone()
                root_batch.node_id = torch.arange(
                    node_counter, node_counter + root_batch.batch_size,
                    device=root_batch.lb.device,
                )
                node_counter += root_batch.batch_size
        state.batch = root_batch
        state.node_counter = node_counter

    def _substitute(self, state: PreparedRoot, keep: torch.Tensor, prepared: Any) -> torch.Tensor:
        """Only import residuals into row CLIMB when row lifting and column cuts agree."""
        net, config, row_climb = self.net, self.config, self.row_climb
        presolve, node_root_fwd = state.presolve, state.node_root_fwd
        assert presolve is not None and node_root_fwd is not None
        profile = self.profile
        from act.back_end.bab.substitution import prove_rows
        lift = (row_climb if config.climb_lift_rows and config.spec_row_lanes
                and config.column_cuts else None)
        keep, reports = prove_rows(
            net, node_root_fwd, presolve, keep,
            self.budget.now() + (.93 if config.expand_cuts else .8) * self.budget.remaining(),
            min(config.max_nodes - state.substitution_nodes, 1_500_000),
            config.profile_search, config.substitution_candidates,
            column_cuts=config.column_cuts, row_climb=lift, shifted=config.shifted_cuts,
            expand=config.expand_cuts, reuse=config.reuse_dual, replay=config.replay_prices,
            bias_columns=config.bias_columns, full_columns=config.full_columns,
            lane_columns=config.lane_columns, prepared=prepared,
        )
        state.substitution_nodes += sum(r.get("nodes", 0) for r in reports)
        profile["substitution"] = reports
        if config.expand_cuts:
            waves = [r for entry in reports for r in
                     (entry, entry.get("first_pass", {}), entry.get("screen", {}))]
            cut_stats = state.cut_stats = {k: sum(r.get(k, 0) for r in waves) for k in
                         ("column_pruned", "reserve_nodes", "reserve_pruned",
                          "saved_bounds", "projected_out", "warm_nodes", "reused_rows",
                          "lane_nodes", "lane_pruned")}
            cut_stats["expanded_rows"] = sum("first_pass" in r for r in reports)
            cut_stats["substitution_s"] = round(sum(
                r.get("build_s", 0.) + r.get("elapsed_s", 0.) for r in reports), 4)
        return keep

    def _rows(self, state: PreparedRoot, presolve_slack: torch.Tensor,
              replay_required: bool, replay_bn_dag: bool) -> VerifyResult | None:
        """Reopen rows before accepting an early proof or shrinking the assertion."""
        net, config, assert_layer = self.net, self.config, self.assert_layer
        profile, policy, climb = self.profile, self.policy, self.climb
        progress_emitter = self.progress_emitter
        root_batch, presolve, node_root_fwd = state.batch, state.presolve, state.node_root_fwd
        assert presolve is not None
        prepared = None
        assert presolve.thresholds is not None
        unproven = unproven_spec_rows(
            presolve_slack, assert_layer.params["kind"],
            torch.maximum(presolve.margins.abs(), presolve.thresholds.abs()),
        ).any(dim=0)
        if replay_required:
            # The presolver can screen a row before alpha optimization.
            # Replay every original rival before any exit or compaction.
            from act.back_end.bab.substitution import prepare_root
            started = self.budget.now()
            try:
                if node_root_fwd is None:
                    raise ValueError("missing unconditional root")
                prepared = prepare_root(net, node_root_fwd, presolve, started + self.budget.remaining(),
                                        replay=state.proof_root)
                checked = prepared[2]
                if checked.shape != unproven.shape:
                    raise ValueError("incomplete root replay")
                presolve_slack, reopened = _checked_rows(checked, presolve.thresholds)
            except (ValueError, TimeoutError, torch.OutOfMemoryError) as exc:
                return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                    "nodes": 1, "reason": "root_replay_unavailable", "detail": str(exc),
                })
            if config.profile_search:
                profile.update(root_replay_s=profile.get("root_replay_s", 0.) + self.budget.now() - started,
                               reopened_rows=torch.where(reopened & ~unproven)[0].tolist())
            unproven = reopened
        total_rows = int(unproven.numel())
        if config.profile_search:
            profile.update(root_elapsed_s=self.budget.elapsed(), root_open_rows=torch.where(unproven)[0].tolist(),
                           root_thresholds=presolve.thresholds.tolist(), root_slack=presolve_slack.tolist())
        policy.seed(presolve.alpha_state)
        if config.profile_search:
            profile.update(root_alpha_layers=len(presolve.alpha_state or {}),
                           root_warm_retained=root_batch.incremental_alpha is not None,
                           policy_alpha_layers=len(policy.root))
        if not bool(unproven.any().item()):
            return self._certified(state, total_rows, substituted=False)
        keep = torch.where(unproven)[0]
        # Row compaction or presplitting may discard the entire root
        # solution. Check concrete inputs before either transformation.
        if (config.recover_witness and presolve.witness_input is not None
                and SolveStatus.SAT in presolve.solution.statuses and self.budget.remaining() > 0.0):
            valid = validate_counterexamples(
                net, presolve.witness_input, tolerance=0.0,
            ).tolist()
            for lane, status in enumerate(presolve.solution.statuses):
                if status != SolveStatus.SAT or not valid[lane]:
                    continue
                if progress_emitter is not None:
                    progress_emitter.finish_terminal(
                        wave=0, status=VerifyStatus.FALSIFIED.name,
                        reason="root_witness", frontier_size=0,
                        node_id=int(root_batch.node_id[lane]) if root_batch.node_id is not None else None,
                        parent_id=-1, depth=0,
                    )
                return VerifyResult(
                    VerifyStatus.FALSIFIED,
                    counterexample=presolve.witness_input[lane].detach().cpu().clone(),
                    metadata={
                        "nodes": root_batch.batch_size, "iterations": 0, "lane": lane,
                        "pool_remaining": 0, "resolved_by": "root_witness",
                        **({"search_profile": profile} if config.profile_search else {}),
                        "spec_rows_total": total_rows, "spec_rows_kept": int(keep.numel()),
                        "root_elapsed_s": self.budget.elapsed(),
                        **(climb.metadata() if climb is not None else {}),
                        **(self.storage_metadata() if climb is not None else {}),
                    },
                )
        if (replay_bn_dag and prepared is not None and config.recover_witness
                and self.budget.remaining() > 0. and assert_layer.params["kind"] == OutKind.TOP1_ROBUST):
            # The independent replay already has an affine map for each
            # rival. Try its support vertex before expanding a residual tree.
            # Ordinary descendants cannot certify decomposed BatchNorm.
            from act.back_end.bab.phase_cover import check_root_vertices

            search = self._phase_search()
            ids = keep[presolve_slack[0, keep].argsort()[:16]]
            rows = presolve.c_rows.index_select(0, ids)
            root = prepared[1]
            vertices = []
            try:
                with torch.no_grad():
                    root._support(root.order[-2], rows.double(), on_input=vertices.append)
                if vertices:
                    check_root_vertices(net, self.root_bounds, vertices[0], rows, search, self.budget.deadline)
            except (AttributeError, KeyError, ValueError, RuntimeError, TypeError) as exc:
                if config.profile_search:
                    profile["vertex_unavailable"] = str(exc)
            if search.witness is not None and self.budget.remaining() > 0.:
                return self._vertex_result(search)
        if (config.substitute and node_root_fwd is not None and self.budget.remaining() > 0
                and assert_layer.params["kind"] == OutKind.TOP1_ROBUST):
            keep = self._substitute(state, keep, prepared)
            if keep.numel() == 0:
                return self._certified(state, total_rows, substituted=True)
        if replay_bn_dag:
            # Ordinary descendants do not carry BatchNorm error budgets.
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                "nodes": state.substitution_nodes, "reason": "incomplete_batchnorm_replay",
                "spec_rows_kept": int(keep.numel()),
                **({"search_profile": profile} if config.profile_search else {}),
            })
        self._compact_rows(state, keep, total_rows, presolve_slack)
        if prepared is not None:
            # Use the same unconditional endpoints for presplits, CLIMB
            # and the subsequent queue, including any reopened rivals.
            assert node_root_fwd is not None
            try:
                state.node_root_fwd = _replayed_bounds(node_root_fwd, prepared[1])
                state.replayed = True
            except (KeyError, ValueError, RuntimeError) as exc:
                return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                    "nodes": state.substitution_nodes, "reason": "root_replay_unavailable", "detail": str(exc),
                })
            if climb is not None and config.climb_relations != "off":
                state.relations = climb.seed_relations(
                    state.node_root_fwd, self.dual_config, deadline=self.budget.root_deadline,
                )
        return None

    def _presplit(self, state: PreparedRoot, provenance: bool) -> None:
        """Construct the initial frontier from the same bounds used to admit relations."""
        root_batch, node_counter, presolve = state.batch, state.node_counter, state.presolve
        config, net, node_root_fwd = self.config, self.net, state.node_root_fwd
        assert presolve is not None
        presplit_k = int(config.presplit_levels)
        presolve_bounds = node_root_fwd if state.replayed else presolve.intermediate_bounds()
        presolve_sensitivities = presolve.neuron_sensitivities()
        if (
            presplit_k > 0
            and root_batch.batch_size == 1
            and presolve_bounds is not None
            and presolve_sensitivities is not None
        ):
            presplit = presplit_root(
                root_batch,
                net,
                presolve_bounds,
                presolve_sensitivities,
                presplit_k,
            )
            if presplit is not None:
                if provenance:
                    assert root_batch.node_id is not None
                    presplit.parent_id = root_batch.node_id.expand(presplit.batch_size).clone()
                    presplit.node_id = torch.arange(node_counter, node_counter + presplit.batch_size, device=presplit.lb.device)
                root_batch = presplit
                node_counter += root_batch.batch_size
        state.batch = root_batch
        state.node_counter = node_counter

    def prepare(self, *, provenance: bool, neuron_splits: bool) -> PreparedRoot | VerifyResult:
        """Return a terminal result or a complete cover for the wave loop."""
        net, config, assert_layer = self.net, self.config, self.assert_layer
        dual_config, profile = self.dual_config, self.profile
        batchnorm_screen = has_batchnorm_decomposition(net)
        replay_required = config.substitute and assert_layer.params["kind"] == OutKind.TOP1_ROBUST
        # Residual branches need the full DAG replay. Its forward and backward
        # passes charge the original BatchNorm errors, including in prove_rows.
        replay_bn_dag = (batchnorm_screen and replay_required
                         and any(layer.kind == LayerKind.ADD for layer in net.layers))
        outcome = self._screen(batchnorm_screen, replay_required, replay_bn_dag)
        if outcome is not None:
            return outcome

        state = self._initial_batch(provenance, neuron_splits)
        if (replay_required and config.root_screen_only and config.interval_root
                and config.screen_rows and config.intermediate_refine_iters == 0
                and config.root_bounds_reuse != "none" and state.batch.batch_size == 1
                and not config.recover_witness):
            outcome = self._fixed_screen(state)
            if outcome is not None:
                return outcome
        self._solve(state, replay_required)
        presolve = state.presolve
        if presolve is not None:
            slack = presolve.spec_row_slack()
            if slack is not None:
                outcome = self._rows(state, slack, replay_required, replay_bn_dag)
                if outcome is not None:
                    return outcome
            self._presplit(state, provenance)

        substitution_nodes = state.substitution_nodes
        if replay_required and not state.replayed:
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                "nodes": substitution_nodes, "reason": "root_replay_unavailable",
            })
        if config.root_screen_only:
            return VerifyResult(VerifyStatus.UNKNOWN, metadata={
                "nodes": substitution_nodes, "reason": "incomplete_root_screen",
                **({"search_profile": profile} if config.profile_search else {}),
            })
        node_root_fwd, spec_keep_rows = state.node_root_fwd, state.spec_keep_rows
        want_cuts = config.phase_cuts or config.multi_bounds or config.multi_dual
        if want_cuts and presolve is not None and node_root_fwd is not None:
            from act.back_end.bab.phase_cuts import find_phase_cuts

            state.phase_cuts = find_phase_cuts(
                net, node_root_fwd, presolve.neuron_sensitivities() or {}, spec_keep_rows,
                dual_config, cap=config.climb_relation_pairs_cap,
                max_tensor_mib=config.intermediate_refine_max_tensor_mib, time_cap=self.budget.root_time_cap(),
            )

            if config.multi_dual:
                from act.back_end.bab.multi_neuron import compile_term
                state.relations = compile_term(state.phase_cuts.support, node_root_fwd)

        # A completed root solve can replace a second solve after its optimization
        # window expires, but only while its spec axis and lane domain still match.
        if state.replayed or spec_keep_rows is not None or bool((state.batch.depths > 0).any().item()):
            state.presolve = None
        return state

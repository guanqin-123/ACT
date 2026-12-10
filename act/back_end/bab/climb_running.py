# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""CPU float64 ground truth for the six-ReLU CLIMB example."""

from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from act.back_end.bab.bab import verify_bab_batched
from act.back_end.bab.branching.branching import BaBSRBranching, BranchingScores
from act.back_end.bab import climb_relations
from act.back_end.bab.climb import ClimbSession
from act.back_end.bab.climb_relations import RelationSearch, root_inputs, sample_preactivations
from act.back_end.bab.node import SubproblemBatch
from act.back_end.core import Bounds, Net
from act.back_end.layer_schema import LayerKind
from act.back_end.net_factory import NetFactory, _lt_spec_climb_running
from act.back_end.solver.solver_dual import DualBatchResult, DualSolver, RelationTerm
from act.config.config import BaBConfig, BackendConfig, DualConfig, load_bab_preset
from act.util.stats import VerifyResult, VerifyStatus
from act.util.device_manager import initialize_device

# Bound rows per relation mode, branching z6 first and z5 first. Section 8.1
# gives 7 plain and 5 with relations in the bound; t=0 cores alone already
# restrict z6- to z5-z6- here.
_EXPECTED_ROWS = {"off": (7, 3), "cores": (5, 3), "cores+bound": (5, 3)}


def _check_relations(
    net: Net, relus: list[int], term: RelationTerm, cores: set[tuple[int, ...]], box: Bounds,
) -> None:
    """Compare R and the t=0 cores with section 8.1, and sample every relation."""
    def neuron(lid: int, index: int) -> int:
        return 2 * relus.index(lid) + index + 1

    found = {(neuron(lid, i), neuron(lid, j)) for lid, pairs in term.pairs.items()
             for i, j in pairs.tolist()}
    print(f"Relations: ACT {sorted(found)}; section 8.1 [(4, 3), (6, 5)]")
    assert found == {(6, 5), (4, 3)}
    print(f"t=0 cores: ACT {sorted(cores)}; section 8.1 [(3, -4), (5, -6)] (z3+ z4-, z5+ z6-)")
    assert cores == {(3, -4), (5, -6)}
    samples = sample_preactivations(net, box, list(term.pairs), root_inputs(box, 100_000, 1))
    for lid, pairs in term.pairs.items():
        gaps = samples[lid][:, pairs[:, 0]] - samples[lid][:, pairs[:, 1]]
        print(f"Layer {lid}: min z_i - z_j over {gaps.shape[0]} samples {gaps.min().item():.6g}")
        assert bool((gaps > 0).all())


def _check_running_example() -> None:
    initialize_device("cpu", "float64")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with TemporaryDirectory(prefix="act-climb-running-") as directory:
        factory = NetFactory(BackendConfig.from_yaml().generation.net_factory,
                             output_dir=directory, write_manifest=False)
        net = factory.create_network("climb_running", _lt_spec_climb_running())
    relus = [layer.id for layer in net.layers if layer.kind == LayerKind.RELU]
    last_relu = relus[-1]
    score = BaBSRBranching.compute_scores
    first_neuron = 1

    def scripted_scores(self: BaBSRBranching, batch: SubproblemBatch, net: Net,
                        unstable_mask: torch.Tensor | None = None, *,
                        bounds_dict: dict[int, Bounds] | None = None,
                        nu_per_layer: dict[int, torch.Tensor] | None = None) -> BranchingScores:
        result = score(self, batch, net, unstable_mask, bounds_dict=bounds_dict,
                       nu_per_layer=nu_per_layer)
        if result.per_layer is not None and last_relu in result.per_layer:
            values = result.per_layer[last_relu]
            priority = values.new_tensor([1e6, 1e6])
            priority[first_neuron] *= 2
            result.per_layer[last_relu] = torch.where(values.isfinite(), priority, values)
        return result

    root_solves: list[DualBatchResult] = []
    solve = DualSolver.solve_spec_batch
    seed = ClimbSession.seed_relations
    find = climb_relations.find_root_relations
    searches: list[RelationSearch] = []

    def observe_solve(*args, **kwargs) -> DualBatchResult:
        result = solve(*args, **kwargs)
        if not root_solves:
            root_solves.append(result)
        return result

    def observe_find(*args, **kwargs) -> RelationSearch:
        searches.append(find(*args, **kwargs))
        return searches[-1]

    def observe_seed(session: ClimbSession, *args, **kwargs) -> RelationTerm | None:
        term = seed(session, *args, **kwargs)
        if first_neuron == 1:
            cores = {tuple(row) for row in session.library.pack(torch.device("cpu")).tolist()}
            _check_relations(net, relus, searches[-1].term, cores, session._root_bounds)
        return term

    for mode, expected in _EXPECTED_ROWS.items():
        config = BaBConfig(**(load_bab_preset("climb_plain") | {"climb_relations": mode}))
        for first_neuron, expected_rows in zip((1, 0), expected):
            root_solves.clear()
            with (
                patch.object(BaBSRBranching, "compute_scores", scripted_scores),
                patch.object(DualSolver, "solve_spec_batch", new=observe_solve),
                patch.object(ClimbSession, "seed_relations", observe_seed),
                patch.object(climb_relations, "find_root_relations", observe_find),
            ):
                result: VerifyResult = verify_bab_batched(net, DualSolver, config, max_batch_size=4,
                                                          dual_config=DualConfig())
            root = root_solves[0]
            if mode == "off" and first_neuron == 1:
                root_bounds = root.reference_bounds
                assert root_bounds is not None
                deck = ((-2, 2), (-2, 2), (-3, 1), (-1, 3), (-2, 2), (-1, 3))
                intervals = [
                    (lo, hi) for lid in relus
                    for lo, hi in zip(root_bounds[lid].lb.flatten().tolist(),
                                      root_bounds[lid].ub.flatten().tolist(), strict=True)
                ]
                for i, (actual, expected_interval) in enumerate(zip(intervals, deck, strict=True), 1):
                    print(f"z{i}: ACT {actual}; section 8.1 {expected_interval}")
                print(f"Root lb of f: ACT {root.margins.item():.12g}; section 8.1 -1.5")
            if mode == "cores+bound" and first_neuron == 1:
                assert root.lambda_state is not None
                print(f"Root lb of f with lambda: ACT {root.margins.item():.12g} "
                      f"(lambda {root.lambda_state.flatten().tolist()}); section 8.1 -1 at lambda 1")
                assert abs(root.margins.item() + 1.0) < 1e-2
            assert result.metadata is not None
            rows = result.metadata["climb_main_bound_row_passes"]
            print(f"relations {mode}, z{5 + first_neuron} first: {result.status.name}; "
                  f"main bound rows {rows}/{expected_rows}")
            assert result.status is VerifyStatus.CERTIFIED
            assert rows == expected_rows

    # Fold (v1): the frontier's last row z5+ z6+ fixes both columns of the last layer.
    folds: list[tuple[list[int], dict[int, Bounds]]] = []
    fold = ClimbSession.fold

    def observe_fold(session: ClimbSession, pool, root_bounds):
        out = fold(session, pool, root_bounds)
        if out is not root_bounds:
            assert session.plan_fold is not None and out is not None
            folds.append((session.plan_fold.literals.tolist(), out))
        return out

    first_neuron = 1
    with (
        patch.object(BaBSRBranching, "compute_scores", scripted_scores),
        patch.object(ClimbSession, "fold", observe_fold),
    ):
        result = verify_bab_batched(net, DualSolver, BaBConfig(**load_bab_preset("climb_tensor")),
                                    max_batch_size=4, dual_config=DualConfig())
    assert result.metadata is not None
    for literals, bounds in folds:
        names = [f"z{abs(code)}{'+' if code > 0 else '-'}" for code in literals]
        print(f"Fold: plan row {names}; root z5 {bounds[last_relu].lb.flatten()[0].item():g}.."
              f"{bounds[last_relu].ub.flatten()[0].item():g}, z6 {bounds[last_relu].lb.flatten()[1].item():g}.."
              f"{bounds[last_relu].ub.flatten()[1].item():g}")
    print(f"climb_tensor (fold columns), z6 first: {result.status.name}; main bound rows "
          f"{result.metadata['climb_main_bound_row_passes']}; cores read after a fold "
          f"{result.metadata['climb_fold_core_rows']}")
    assert result.status is VerifyStatus.CERTIFIED
    assert [literals for literals, _ in folds] == [[5, 6]]


if __name__ == "__main__":
    _check_running_example()

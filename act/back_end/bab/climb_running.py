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
from act.back_end.bab.node import SubproblemBatch
from act.back_end.core import Bounds, Net
from act.back_end.layer_schema import LayerKind
from act.back_end.net_factory import NetFactory, _lt_spec_climb_running
from act.back_end.solver.solver_dual import DualBatchResult, DualSolver
from act.config.config import BaBConfig, BackendConfig, DualConfig, load_bab_preset
from act.util.stats import VerifyStatus
from act.util.device_manager import initialize_device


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

    config = BaBConfig(**load_bab_preset("climb_plain"))
    root_solves: list[DualBatchResult] = []
    solve = DualSolver.solve_spec_batch

    def observe_solve(*args, **kwargs) -> DualBatchResult:
        result = solve(*args, **kwargs)
        if not root_solves:
            root_solves.append(result)
        return result

    for first_neuron, expected_rows in ((1, 7), (0, 3)):
        with (
            patch.object(BaBSRBranching, "compute_scores", scripted_scores),
            patch.object(DualSolver, "solve_spec_batch", new=observe_solve),
        ):
            result = verify_bab_batched(net, DualSolver, config, max_batch_size=4,
                                        dual_config=DualConfig())
            if first_neuron == 1:
                root = root_solves[0]
                root_bounds = root.reference_bounds
                assert root_bounds is not None
                deck = ((-2, 2), (-2, 2), (-3, 1), (-1, 3), (-2, 2), (-1, 3))
                intervals = [
                    (lo, hi) for lid in relus
                    for lo, hi in zip(root_bounds[lid].lb.flatten().tolist(),
                                      root_bounds[lid].ub.flatten().tolist(), strict=True)
                ]
                for i, (actual, expected) in enumerate(zip(intervals, deck, strict=True), 1):
                    print(f"z{i}: ACT {actual}; section 8.1 {expected}")
                print(f"Root lb of f: ACT {root.margins.item():.12g}; section 8.1 -1.5")
        assert result.metadata is not None
        rows = result.metadata["climb_main_bound_row_passes"]
        print(f"z{5 + first_neuron} first: {result.status.name}; main bound rows {rows}/{expected_rows}")
        assert result.status is VerifyStatus.CERTIFIED
        assert rows == expected_rows


if __name__ == "__main__":
    _check_running_example()

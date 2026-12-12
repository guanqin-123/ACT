# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Regression cases from soundness reviews.

Most cases build a small network whose property fails at a known input, check
that input on the concrete network, and run branch and bound: the verdict must
not be CERTIFIED. The others check that no region of the input or of the
search is lost or widened on the way. The module runs on CUDA when one is
available, otherwise on the CPU, in float32 and float64.
"""

from dataclasses import replace
from tempfile import TemporaryDirectory
from typing import Any, Callable
from unittest.mock import patch

import torch

from act.back_end.bab import frontier_wave
from act.back_end.bab.bab import verify_bab_batched
from act.back_end.core import Net
from act.back_end.layer_schema import LayerKind
from act.back_end.net_factory import NetFactory, _lt_assert_le, _lt_input
from act.back_end.solver.solver_torchlp import TorchLPSolver
from act.config.config import (
    BaBConfig, BackendConfig, ConfigError, DualConfig, build_vnncomp_bab_config, load_bab_preset,
)
from act.util.device_manager import get_default_device, get_default_dtype, initialize_device
from act.util.stats import VerifyStatus

_RELU: dict[str, Any] = {"kind": LayerKind.RELU.value, "params": {}}


def _dense(weight: list[list[float]], bias: list[float]) -> dict[str, Any]:
    device, dtype = get_default_device(), get_default_dtype()
    w = torch.tensor(weight, device=device, dtype=dtype)
    return {"kind": LayerKind.DENSE.value, "params": {
        "in_features": w.shape[1], "out_features": w.shape[0], "weight": w,
        "bias": torch.tensor(bias, device=device, dtype=dtype),
    }}


def _net(name: str, layers: list[dict[str, Any]]) -> Net:
    with TemporaryDirectory(prefix="act-soundness-") as directory:
        factory = NetFactory(BackendConfig.from_yaml().generation.net_factory,
                             output_dir=directory, write_manifest=False)
        return factory.create_network(name, {"layers": layers})


def _configs(name: str) -> tuple[BaBConfig, DualConfig]:
    """A BaB preset, or the VNN-COMP runner profile of the scored runs (``babsr``)."""
    if name == "babsr":
        return build_vnncomp_bab_config(name, solver_tier="dual_alpha_eta")
    return BaBConfig(**load_bab_preset(name)), DualConfig(n_iters=8)


def _verdict(net: Net, name: str, *, batch: int = 8, **overrides: Any) -> VerifyStatus:
    config, dual = _configs(name)
    result = verify_bab_batched(net, solver_factory=TorchLPSolver, config=replace(config, **overrides),
                                max_batch_size=batch, time_budget_s=60.0, dual_config=dual)
    return result.status


def narrow_relu() -> None:
    """10^13 ReLU(10^-13 x) <= 0.5 on [-1, 1] fails at x = 1.

    An upper ReLU slope computed as u / max(u - l, 1e-12) is 0.1 instead of 0.5
    on [-1e-13, 1e-13], so the relaxation no longer bounds the ReLU from above.
    """
    assert 1e13 * max(1e-13 * 1.0, 0.0) > 0.5
    net = _net("narrow_relu", _lt_input([1, 1], -1.0, 1.0) + [
        _dense([[1e-13]], [0.0]), _RELU, _dense([[1e13]], [0.0]), _lt_assert_le([1.0], 0.5),
    ])
    for preset in ("babsr", "climb_tensor"):
        status = _verdict(net, preset)
        assert status != VerifyStatus.CERTIFIED, f"{preset}: false property CERTIFIED"


def wave_collect_out_of_memory() -> None:
    """ReLU(x1) + ReLU(x2) <= 1.5 on [-1, 1]^2 fails at (1, 1).

    With several wave blocks, an out-of-memory failure while a block's Lift is
    collected must leave that block's rows in the frontier: each collect is
    failed once in its own run, and none of the runs may certify.
    """
    assert max(1.0, 0.0) + max(1.0, 0.0) > 1.5
    net = _net("wave_collect_oom", _lt_input([1, 2], -1.0, 1.0) + [
        _dense([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0]), _RELU,
        _dense([[1.0, 1.0]], [0.0]), _lt_assert_le([1.0], 1.5),
    ])
    overrides = dict(climb_wave_blocks=4, presplit_levels=2, frontier_mem_safety=0.65,
                     frontier_offload=False)
    collect = frontier_wave.WaveBlocks._collect
    calls = 0

    def counting(self: frontier_wave.WaveBlocks, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return collect(self, *args, **kwargs)

    with patch.object(frontier_wave.WaveBlocks, "_collect", counting):
        assert _verdict(net, "climb_tensor", batch=4, **overrides) != VerifyStatus.CERTIFIED
    assert calls > 0, "the case no longer reaches a block collect"
    for fail_at in range(1, calls + 1):
        seen = 0

        def failing(self: frontier_wave.WaveBlocks, *args: Any, **kwargs: Any) -> Any:
            nonlocal seen
            seen += 1
            if seen == fail_at:
                raise torch.cuda.OutOfMemoryError("injected block collect failure")
            return collect(self, *args, **kwargs)

        with patch.object(frontier_wave.WaveBlocks, "_collect", failing):
            status = _verdict(net, "climb_tensor", batch=4, **overrides)
        assert status != VerifyStatus.CERTIFIED, f"collect {fail_at}/{calls} failed: CERTIFIED"


def mutated_config_rejected() -> None:
    """CLIMB with spec_row_lanes switched on after construction must not run.

    A core proved for one spec row would be reused for another; the check that
    forbids the combination has to hold when BaB starts, not only when the
    configuration object is built.
    """
    net = _net("mutated_config", _lt_input([1, 1], -1.0, 1.0) + [
        _dense([[1.0]], [0.0]), _RELU, _dense([[1.0]], [0.0]), _lt_assert_le([1.0], 0.5),
    ])
    config = BaBConfig(**load_bab_preset("climb_plain"))
    config.spec_row_lanes = True
    try:
        verify_bab_batched(net, solver_factory=TorchLPSolver, config=config, max_batch_size=8,
                           time_budget_s=60.0, dual_config=DualConfig(n_iters=8))
    except ConfigError:
        return
    raise AssertionError("CLIMB with spec_row_lanes set after construction was not rejected")


def input_split_rows_keep_their_box() -> None:
    """The tensor frontier stores one input box, the root's: rows with their own box are refused.

    Rows of an input split stored there came back with the root box after a pop.
    """
    from types import SimpleNamespace

    from act.back_end.bab.frontier import TensorFrontier

    device, dtype = get_default_device(), get_default_dtype()
    root_lb = torch.full((1, 2), -1.0, device=device, dtype=dtype)
    root_ub = -root_lb
    slab = TensorFrontier.__new__(TensorFrontier)
    slab.lb, slab.ub = root_lb, root_ub
    slab.shape = SimpleNamespace(decisions=4, alpha_rows=1, relations=0)
    slab.plan = SimpleNamespace(layers={})
    slab.alpha_keys = {}
    decisions = torch.zeros((2, 1), device=device, dtype=torch.long)

    def rows(lb: torch.Tensor, ub: torch.Tensor) -> Any:
        return SimpleNamespace(lb=lb, ub=ub, decision_literals=decisions, incremental_alpha=None,
                               incremental_lambda=None)

    shared = rows(root_lb.expand(2, -1), root_ub.expand(2, -1))
    copied = rows(root_lb.repeat(2, 1), root_ub.repeat(2, 1))
    split_ub = root_ub.repeat(2, 1)
    split_ub[0, 0] = 0.0
    split = rows(root_lb.repeat(2, 1), split_ub)
    assert slab.can_store(shared) and slab.can_store(copied)
    assert not slab.can_store(split), "rows of an input split were accepted with the root box"


def fsb_keeps_original_behavior() -> None:
    """branching_method="fsb" keeps its original per-candidate probes.

    When fsb was mapped to the batched filtered probe, climb_refined stopped
    certifying the random MLPs 47 and 113 of the A/B script within 24 nodes;
    the original fsb certifies both.
    """
    from act.back_end.bab.climb_ab import _random_mlp

    with TemporaryDirectory(prefix="act-soundness-") as directory:
        factory = NetFactory(BackendConfig.from_yaml().generation.net_factory,
                             output_dir=directory, write_manifest=False)
        for seed in (47, 113):
            torch.manual_seed(0)
            net = _random_mlp(factory, seed)
            config = replace(BaBConfig(**load_bab_preset("climb_refined")), branching_method="fsb",
                             max_nodes=24, max_depth=8)
            result = verify_bab_batched(net, solver_factory=TorchLPSolver, config=config, max_batch_size=4,
                                        time_budget_s=120.0, dual_config=DualConfig(n_iters=12))
            assert result.status == VerifyStatus.CERTIFIED, f"random MLP {seed}: {result.status.name}"


def asymmetric_conv_geometry() -> None:
    """A 1x1 identity convolution with stride (1, 2) and padding (0, 1) on a 1x3 row.

    The padded row is [0, x0, x1, x2, 0] and stride 2 reads positions 0, 2, 4, so
    the output is [0, x1, 0] and out[0] <= -0.5 is false. Collapsing stride and
    padding to their first values analysed another convolution and certified it.
    """
    device, dtype = get_default_device(), get_default_dtype()
    net = _net("asymmetric_conv", _lt_input([1, 1, 1, 3], -1.0, -0.75) + [
        {"kind": LayerKind.CONV2D.value, "params": {
            "in_channels": 1, "out_channels": 1, "kernel_size": 1, "stride": [1, 2], "padding": [0, 1],
            "dilation": 1, "groups": 1, "input_shape": [1, 1, 1, 3], "output_shape": [1, 1, 1, 3],
            "weight": torch.ones((1, 1, 1, 1), device=device, dtype=dtype),
            "bias": torch.zeros(1, device=device, dtype=dtype),
        }},
        {"kind": LayerKind.FLATTEN.value, "params": {"start_dim": 1}},
        _lt_assert_le([1.0, 0.0, 0.0], -0.5),
    ])
    for name in ("babsr", "climb_tensor"):
        status = _verdict(net, name)
        assert status != VerifyStatus.CERTIFIED, f"{name}: false property CERTIFIED"


def maxpool_cache_needs_its_parent_box() -> None:
    """A MaxPool dominance cached for one parent box must not serve another with the same pooled box.

    Parent box A = [1, 2] x [0, 1] and B = [1, 2] x [0, 2] both pool to [1, 2]; on
    A the first input dominates, on B it does not. With A's cache, backward on B
    returned -x1 for -max(x1, x2), which is -1 > -2 at the point (1, 2).
    """
    from act.back_end.core import Bounds, Layer
    from act.back_end.dual_tf.tf_cnn import backward_maxpool2d

    device, dtype = get_default_device(), get_default_dtype()

    def row(*values: float) -> torch.Tensor:
        return torch.tensor([values], device=device, dtype=dtype)

    layer = Layer(1, LayerKind.MAXPOOL2D.value, {
        "kernel_size": [1, 2], "stride": [1, 2], "padding": 0,
        "input_shape": [1, 1, 1, 2], "output_shape": [1, 1, 1, 1],
    }, [0, 1], [2])
    layer.cache.update({
        "maxpool_argmax_flat": torch.zeros((1, 1), device=device, dtype=torch.long),
        "maxpool_dominant": torch.ones((1, 1), device=device, dtype=torch.bool),
        "maxpool_lb": row(1.0), "maxpool_ub": row(2.0), "maxpool_parent_kind": LayerKind.INPUT.value,
    })
    pooled = Bounds(row(1.0), row(2.0))
    (coefficients,), constant = backward_maxpool2d(
        layer, row(-1.0), {0: Bounds(row(1.0, 0.0), row(2.0, 2.0)), 1: pooled}, [0])
    affine = float((coefficients * row(1.0, 2.0)).sum() + constant.sum())
    assert affine <= -2.0 + 1e-12, f"stale MaxPool cache: affine bound {affine} above the objective -2"
    # On A itself the dominance holds and is used: -max(x1, x2) = -x1 there.
    (coefficients,), _ = backward_maxpool2d(
        layer, row(-1.0), {0: Bounds(row(1.0, 0.0), row(2.0, 1.0)), 1: pooled}, [0])
    assert coefficients.tolist() == [[-1.0, 0.0]], f"valid MaxPool dominance not used: {coefficients.tolist()}"


def merge_rollback_keeps_released_rows() -> None:
    """A slot released by a merge must not be reused before its wave commits.

    A merge rewrites one row of a complementary pair and releases the other. If
    a child pushed later in the same wave took the released slot, a rollback
    marked it live again with the child's signs in it.
    """
    from types import SimpleNamespace

    from act.back_end.bab.frontier import TensorFrontier
    from act.back_end.bab.frontier_pool import SlabTopKBounding

    device = get_default_device()
    slab = TensorFrontier.__new__(TensorFrontier)
    slab.capacity, slab.nfree, slab.sign_keys = 4, 2, {}
    slab.free = torch.tensor([3, 2, 0, 0], device=device, dtype=torch.int32)
    slab.live = torch.tensor([True, True, False, False], device=device)
    slab.S = torch.tensor([[1, 1], [-1, 1], [0, 0], [0, 0]], device=device, dtype=torch.int8)
    slab.shape = SimpleNamespace(stamps=False)
    pool = SlabTopKBounding.__new__(SlabTopKBounding)
    pool.slab, pool.transaction, pool.climb_copies = slab, None, None
    pool.slots = torch.tensor([0, 1], device=device)
    before = slab.S.clone()

    checkpoint = pool.begin_transaction()
    pool.journal(torch.tensor([0], device=device), ("S",), torch.tensor([1], device=device))
    pool.release(torch.tensor([1], device=device))
    slab.S[0] = torch.tensor([0, 1], device=device, dtype=torch.int8)
    pool.slots = torch.tensor([0], device=device)
    child = int(slab.free[slab.nfree - 1])
    slab.nfree -= 1
    slab.S[child] = 9
    assert child != 1, "a child pushed in the merge's wave reused the released slot"
    pool.restore(checkpoint)
    assert pool.slots.tolist() == [0, 1] and bool(slab.live[1])
    assert torch.equal(slab.S[:2], before[:2]), "rollback did not restore the merged pair"

    pool.begin_transaction()
    pool.release(torch.tensor([1], device=device))
    pool.commit_transaction()
    assert int(slab.free[slab.nfree - 1]) == 1 and not bool(slab.live[1])


CASES: tuple[Callable[[], None], ...] = (
    narrow_relu, wave_collect_out_of_memory, mutated_config_rejected, input_split_rows_keep_their_box,
    fsb_keeps_original_behavior, asymmetric_conv_geometry, maxpool_cache_needs_its_parent_box,
    merge_rollback_keeps_released_rows,
)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for dtype in ("float32", "float64"):
        initialize_device(device, dtype)
        torch.manual_seed(0)
        for case in CASES:
            case()
            print(f"PASS {case.__name__} ({device}, {dtype})")

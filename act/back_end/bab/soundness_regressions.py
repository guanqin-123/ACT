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
from act.back_end.core import Bounds, Layer, Net
from act.back_end.dual_tf.tf_forward import compute_forward_bounds, interval_seed
from act.back_end.solver.solver_dual import DualSolver
from act.front_end.specs import InKind, OutKind, OutputSpec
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
                                        time_budget_s=100.0, dual_config=DualConfig(n_iters=12))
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


def _single_operator(
    kind: str, params: dict[str, Any], lo: torch.Tensor, hi: torch.Tensor,
    row: list[float], threshold: float,
) -> tuple[Net, OutputSpec]:
    x = list(range(lo.shape[1]))
    y = list(range(len(x), len(x) + len(row)))
    spec = OutputSpec(kind=OutKind.LINEAR_LE, c=lo.new_tensor(row), d=lo.new_tensor(threshold))
    layers = [
        Layer(0, "INPUT", {"shape": params["input_shape"], "dtype": str(lo.dtype)}, [], x),
        Layer(1, "INPUT_SPEC", {"kind": InKind.BOX, "lb": lo, "ub": hi}, x, x),
        Layer(2, kind, params, x, y),
        Layer(3, "ASSERT", spec.encode_linear(1, len(y), lo.device, lo.dtype), y, []),
    ]
    return Net(layers, {0: [], 1: [0], 2: [1], 3: [2]}, {0: [1], 1: [2], 2: [3], 3: []}), spec


def dense_cancellation_inclusion() -> None:
    """The real result of a dot product with terms 2**p, -1, -2**p is -1.

    Test both summation in one neuron and summation by an objective. In
    the latter case the adjoint coefficients themselves can lose the -1.
    """
    dtype = get_default_dtype()
    scale = 2. ** (25 if dtype == torch.float32 else 54)
    terms = [scale, -1., -scale]
    solver = DualSolver()
    for weights, row in (([terms], [-1.]), ([[t] for t in terms], [-1.] * 3)):
        x = torch.ones(1, len(weights[0]), device=get_default_device(), dtype=dtype)
        op = _dense(weights, [0.] * len(weights))
        params = dict(op["params"], input_shape=tuple(x.shape), output_shape=(1, len(weights)))
        net, spec = _single_operator("DENSE", params, x, x, row, .5)
        for upper in (x, torch.nextafter(x, torch.full_like(x, torch.inf))):
            bounds, frame, _ = compute_forward_bounds(net, x, upper)
            if len(row) == 1:
                assert bounds[2].lb.item() <= -1 <= bounds[2].ub.item()
            res = solver.compute_certified_bound(net, bounds, -x.new_tensor([row]), forward_frame=frame)
            for value in (res.dual_margins, res.forward_margins, res.margins):
                assert value is not None and value.isfinite().all() and value.item() <= -1
        assert not bool(solver.evaluate_spec(net, spec).certified)
    if x.is_cuda:
        # Exercise the real optimized path. Even a host-to-device copy
        # of a scalar can invalidate capture and poison the next query.
        from act.back_end.dual_tf.tf_mlp import backward_dense
        nu = -x.new_tensor([row])
        def evaluate():
            return backward_dense(net.by_id[2], nu, bounds, [1], guarded=True)
        stream = torch.cuda.Stream(device=x.device)
        current = torch.cuda.current_stream(x.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            reference, offset = evaluate()
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replay, term = evaluate()
        graph.replay()
        torch.testing.assert_close(replay[0], reference[0], rtol=0., atol=0.)
        torch.testing.assert_close(term, offset, rtol=0., atol=0.)


def spatial_endpoint_inclusion() -> None:
    """A tiny negative endpoint amplified to -1 must survive both proof passes."""
    dtype = get_default_dtype()
    bits = 25 if dtype == torch.float32 else 54
    lo = torch.tensor([[-2. ** -bits]], device=get_default_device(), dtype=dtype)
    hi = torch.ones_like(lo)
    for kind, rank in (("CONV3D", 3), ("CONVTRANSPOSE2D", 2)):
        shape = (1,) * (rank + 2)
        params = dict(in_channels=1, out_channels=1, kernel_size=1, stride=1, padding=0,
                      groups=1, dilation=1, input_shape=shape, output_shape=shape,
                      weight=lo.new_full(shape, 2. ** bits), bias=None)
        net, spec = _single_operator(kind, params, lo, hi, [-1.], .5)
        solver = DualSolver()
        bounds, frame, _ = compute_forward_bounds(net, lo, hi)
        assert bounds[2].lb.item() <= -1 and bounds[2].ub.item() >= 2. ** bits
        res = solver.compute_certified_bound(net, bounds, hi, forward_frame=frame)
        assert res.margins.item() <= -1 and not bool(solver.evaluate_spec(net, spec).certified)
        with interval_seed():
            box, seed, _ = compute_forward_bounds(net, lo, hi)
            assert box[2].lb.item() <= -1 and seed is not None and seed.lin.A_lb is None

        # A final ULP alone would not cover this cancelled reduction.
        params = dict(params, in_channels=3, input_shape=(1, 3, *shape[2:]))
        weight_shape = (1, 3) if rank == 3 else (3, 1)
        params["weight"] = lo.new_tensor([2. ** bits, -1., -2. ** bits]).reshape(*weight_shape, *shape[2:])
        point = hi.expand(1, 3)
        net, _ = _single_operator(kind, params, point, point, [-1.], .5)
        box, frame, _ = compute_forward_bounds(net, point, point)
        assert box[2].lb.item() <= -1 <= box[2].ub.item()
        assert solver.compute_certified_bound(net, box, hi, forward_frame=frame).margins.item() <= -1


def conv1d_dispatch_precision() -> None:
    """An FP32 model must give the same FP64 adjoint across the matrix threshold."""
    from act.back_end.dual_tf.tf_cnn import backward_conv1d

    for n in (1024, 1025):
        nu = torch.ones(1, n, device=get_default_device(), dtype=torch.float64)
        layer = Layer(2, "CONV1D", dict(
            in_channels=1, out_channels=1, kernel_size=1, stride=1, padding=0, dilation=1,
            groups=1, input_shape=(1, 1, n), output_shape=(1, 1, n),
            weight=nu.new_full((1, 1, 1), 2.).float(), bias=nu.new_full((1,), .5).float(),
        ), list(range(n)), list(range(n, 2 * n)))
        (coeff,), term = backward_conv1d(layer, nu, {}, [1])
        torch.testing.assert_close(coeff, 2 * nu)
        torch.testing.assert_close(term, nu.new_tensor([-.5 * n]))


def softmax_shift_and_lanes() -> None:
    """Equal logits yield 1/2 even when an unshifted denominator squared overflows."""
    from act.back_end.dual_tf.tf_transformer import backward_softmax

    dtype = get_default_dtype()
    ref = torch.zeros(1, 2, device=get_default_device(), dtype=dtype)
    shape = (1, 2, 1)
    params = dict(input_shape=shape, output_shape=shape, axis=1)
    margins = []
    for shift in (0., 50. if dtype == torch.float32 else 400.):
        lo = ref + shift
        hi = lo + .1
        net, spec = _single_operator("SOFTMAX", params, lo, hi, [-1., 0.], -.75)
        bounds, frame, _ = compute_forward_bounds(net, lo, hi)
        solver = DualSolver()
        result = solver.compute_certified_bound(net, bounds, ref.new_tensor([[1., 0.]]), forward_frame=frame)
        assert .47 < result.margins.item() <= .5 and not bool(solver.evaluate_spec(net, spec).certified)
        margins.append(result.margins)
        v = ref.new_tensor([[1., 0.], [0., -1.], [1., 1.]]).repeat(2, 1)
        (a,), b = backward_softmax(net.by_id[2], v, {2: Bounds(lo, hi)}, [1], M=3)
        (c,), d = backward_softmax(net.by_id[2], v, {2: Bounds(lo.expand(2, -1), hi.expand(2, -1))}, [1], M=3)
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, d)
        assert bool(((a * lo).sum(1) + b <= .5 * v.sum(1)).all())
    torch.testing.assert_close(*margins)
    # Exceed the range of the Taylor enclosure. The simplex remains valid.
    (a,), b = backward_softmax(net.by_id[2], v, {2: Bounds(ref - 1000, ref + 1000)}, [1], M=3)
    assert bool((a == 0).all()) and bool((b <= v.amin(1)).all())


def fixed_relu_slopes_rejected() -> None:
    """ReLU(x) - 2 ReLU(x+1) + 2 equals -1 at x=1. Alpha=2 used to certify."""
    net = _net("fixed_slopes", _lt_input([1, 1], -1., 1.) + [
        _dense([[1.], [1.]], [0., 1.]), _RELU, _dense([[1., -2.]], [2.]), _lt_assert_le([-1.], .5)])
    hi = torch.ones(1, 1, device=get_default_device(), dtype=get_default_dtype())
    bounds, _, _ = compute_forward_bounds(net, -hi, hi)
    spec = OutputSpec(kind=OutKind.LINEAR_LE, c=hi.new_tensor([-1.]), d=hi.new_tensor(.5))
    solver = DualSolver()

    def run(slopes):
        return solver.solve_spec_batch(net, bounds, spec, optimize=True, dual_config=DualConfig(n_iters=1),
                                       input_shape=(1,), fixed_slopes=slopes)

    valid = hi.expand(1, 2)
    assert run({3: valid}).margins.item() <= -1
    with patch.object(solver, "compute_certified_bound", side_effect=AssertionError):
        for slopes in ({2: valid}, {3: hi}, {3: valid.expand(2, -1)}, {3: valid.expand(1, 2, -1)},
                       {3: valid * 2}, {3: -valid}, {3: valid * torch.nan}, {3: valid * torch.inf}):
            try:
                run(slopes)
            except ValueError:
                continue
            raise AssertionError("invalid fixed ReLU slopes accepted")


def substitution_root_rounding() -> None:
    """The upper input is one ULP above 1, so the first ReLU reaches 1/2."""
    from act.back_end.net_factory import _lt_assert_top1
    from act.util.counterexample import validate_counterexamples

    scale = 1. / torch.finfo(get_default_dtype()).eps
    net = _net("substitution_endpoint", _lt_input([1, 2], -1., 1.) + [
        _dense([[1., 0.], [0., 1.]], [0., 0.]),
        _dense([[scale, 0.], [0., 1.], [0., 1.]], [-scale, 0., 0.]),
        _dense([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], [-.5, 0., 0.]),
        _RELU, _dense([[-1., 1., -1.], [0., 0., 0.]], [.25, 0.]), _lt_assert_top1(0),
    ])
    box = net.by_id[1].params
    box["lb"][0, 0], box["ub"][0, 0] = 1., 1. + 1. / scale
    bounds, _, _ = compute_forward_bounds(net, box["lb"], box["ub"])
    assert bounds[2].lb[0, 0] <= 1. and bounds[2].ub[0, 0] >= 1. + 1. / scale
    assert bounds[5].lb[0, 0] <= -.5 and bounds[5].ub[0, 0] >= .5
    assert validate_counterexamples(net, box["ub"], tolerance=0.).all()
    for interval in (False, True):
        for refine in ("none", "all"):
            status = _verdict(net, "babsr", substitute=True, max_nodes=64,
                              interval_root=interval, intermediate_refine=refine)
            assert status != VerifyStatus.CERTIFIED, (interval, refine, status)


def climb_relation_cancellation() -> None:
    """A large common offset must not exchange the order of two Dense rows."""
    from act.back_end.bab.climb import ClimbSession
    from act.util.counterexample import validate_counterexamples

    device = get_default_device()
    seed = ClimbSession.seed_relations
    seen = []

    def observe(session, *args, **kwargs):
        term = seed(session, *args, **kwargs)
        seen.append(session.metrics.relation_stats)
        assert term is None and session.library.core_count == 0, (case, term)
        return term

    for a in (1/16, 1.):
        for preset in ("native", "runner"):
            for mode in ("off", "cores", "cores+bound"):
                case = (get_default_dtype(), a, preset, mode)
                torch.manual_seed(42)
                net = _net("relation_cancellation", _lt_input([1, 2], 1., 1 + 1048579 * 2.**-23) + [
                    _dense([[16384., a], [0., a]], [-16384 - 17*a/16, -17*a/16 + 2.**-11]),
                    _RELU, _dense([[-1., 1.]], [0.]), _lt_assert_le([1.], 2.**-12),
                ])
                point = torch.tensor([[1., 17/16]], device=device, dtype=get_default_dtype())
                assert validate_counterexamples(net, point, tolerance=0.).all(), case
                if preset == "native":
                    config, dual = BaBConfig(**load_bab_preset("climb_tensor")), DualConfig()
                else:
                    config, dual = build_vnncomp_bab_config("climb_tensor")
                seen.clear()
                with patch.object(ClimbSession, "seed_relations", observe):
                    result = verify_bab_batched(
                        net, DualSolver, replace(config, climb_relations=mode),
                        max_batch_size=4, time_budget_s=15., dual_config=dual,
                    )
                if mode != "off" and device.type == "cpu":
                    assert len(seen) == 1 and seen[0]["climb_relation_pairs"] == 0, case
                    assert seen[0]["climb_relation_sample_ordered"] == 1, case
                else:
                    assert not seen or all(not r["climb_relation_pairs"] for r in seen), case
                assert result.status is VerifyStatus.FALSIFIED, case
                assert result.counterexample is not None, case
                x = result.counterexample.to(point).reshape_as(point)
                assert validate_counterexamples(net, x, tolerance=0.).all(), case


CASES: tuple[Callable[[], None], ...] = (
    climb_relation_cancellation, narrow_relu, wave_collect_out_of_memory, mutated_config_rejected, input_split_rows_keep_their_box,
    fsb_keeps_original_behavior, asymmetric_conv_geometry, maxpool_cache_needs_its_parent_box,
    merge_rollback_keeps_released_rows, dense_cancellation_inclusion, spatial_endpoint_inclusion,
    conv1d_dispatch_precision,
    softmax_shift_and_lanes, fixed_relu_slopes_rejected, substitution_root_rounding,
)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for dtype in ("float32", "float64"):
        initialize_device(device, dtype)
        torch.manual_seed(0)
        for case in CASES:
            case()
            print(f"PASS {case.__name__} ({device}, {dtype})")

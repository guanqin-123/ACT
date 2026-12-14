# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Run and compare the fixed CLIMB CPU float64 baseline suite."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import random
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import torch

    from act.back_end.core import Net
    from act.back_end.net_factory import NetFactory
    from act.util.stats import VerifyResult

type Json = str | int | float | bool | None | list[Json] | dict[str, Json]

# Not act.util.path_config: importing any act module here would fix the checkout before
# --act-root selects one (see _run); the nets directory comes from the selected checkout.
SOURCE_ROOT: Final = Path(__file__).resolve().parents[3]
# Run progress and errors; _main prints the bare message. The compare verdict stays on stdout.
log = logging.getLogger("act.climb_ab")
PRESETS: Final = ("climb_plain", "climb_refined", "climb")
# Hidden widths and the number of repeated pairs in the final hidden layer.
MLPS: Final = {11: ((4,), 1), 29: ((5, 5), 2), 47: ((5, 7, 6), 3),
               71: ((8, 7), 0), 113: ((4, 7, 8), 2)}
NETS: Final = (
    "mlp_plain_3x8_64x64_3962224133",
    "layer_testing_climb_reuse",
    "cnn2d_plain_4x1x8x8_32x8x16_4023708073",
)
PLAIN_OVERRIDES: Final = {
    "climb_theta": 0.0, "climb_recheck_k": 0,
    "climb_complement_bounding": False, "climb_steer": False,
}


def _random_mlp(factory: NetFactory, seed: int) -> Net:
    """Mix ordinary random nets with different numbers of canceling pairs."""
    import torch

    from act.back_end.layer_schema import LayerKind
    from act.back_end.net_factory import _lt_assert_le, _lt_input
    from act.util.device_manager import get_default_device, get_default_dtype

    rng = torch.Generator().manual_seed(seed)
    layers = _lt_input([1, 3], -1.0, 1.0)
    hidden, pairs = MLPS[seed]
    widths = (3, *hidden, 1)
    for index, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
        # Drawn on the generator's device, so every device gets the same nets.
        weight = torch.randn(n_out, n_in, generator=rng, dtype=torch.float64, device=rng.device) / n_in**0.5
        bias = torch.randn(n_out, generator=rng, dtype=weight.dtype, device=rng.device) * 0.04
        if index == len(hidden) and pairs:
            amplitudes = 0.6 + weight[0, :pairs].abs()
            weight *= 0.04
            weight[0, :pairs] = amplitudes
            weight[0, pairs:2 * pairs] = -amplitudes
            bias.zero_()
        if index == len(hidden) - 1 and pairs:
            weight[pairs:2 * pairs] = weight[:pairs]
            bias[pairs:2 * pairs] = bias[:pairs]
        layers.append({"kind": LayerKind.DENSE.value, "params": {
            "in_features": n_in, "out_features": n_out,
            "weight": weight.to(get_default_device(), get_default_dtype()),
            "bias": bias.to(get_default_device(), get_default_dtype()),
        }})
        if n_out != 1:
            layers.append({"kind": LayerKind.RELU.value, "params": {}})
    layers.append(_lt_assert_le([1.0], 0.05 if pairs else 0.2))
    return factory.create_network(f"random_mlp_{seed}", {"layers": layers})


def _running_example(factory: NetFactory) -> Net:
    from act.back_end import net_factory

    name = "layer_testing_climb_running"
    if name in net_factory.LAYER_TESTING_SPECS:
        builder = net_factory.LAYER_TESTING_SPECS[name]
    else:
        # The old tree provides the engine and factory API, but not this fixture.
        spec = importlib.util.spec_from_file_location(
            "_climb_ab_fixtures", SOURCE_ROOT / "act/back_end/net_factory.py",
        )
        assert spec is not None and spec.loader is not None
        fixtures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixtures)
        builder = fixtures.LAYER_TESTING_SPECS[name]
    return factory.create_network(name, builder())


def _behavior(fields: dict[str, Json]) -> dict[str, Json]:
    return {key: _hex_floats(value) for key, value in fields.items()
            if not key.endswith("_time_s") and key != "elapsed_s" and "bytes" not in key}


def _hex_floats(value: Json) -> Json:
    """Preserve exact values, including the sign of zero, throughout JSON."""
    if isinstance(value, dict):
        return {key: _hex_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_hex_floats(item) for item in value]
    if isinstance(value, float):
        assert not math.isnan(value), "NaN cannot be compared with float.hex"
        return value.hex()
    return value


class _BoundTrace(list[dict[str, Json]]):
    """Trace rows extended with the bounds verify_bab_batched reports to its BoundObserver.

    ``global_lower_bound`` is the lowest bound over every row bounded so far that is still
    open or that its own bound proved; rows discharged by a CLIMB core carry no bound and are
    left out. Before any wave it is the root bound.
    """

    def __init__(self) -> None:
        super().__init__()
        self.root_lb: float | None = None
        self.best: float | None = None
        self.worst: float | None = None
        self.proved_min: float | None = None
        self.global_lb: float | None = None
        self._pending: dict[str, Json] | None = None

    def root(self, lower_bounds: torch.Tensor) -> None:
        self.root_lb = float(lower_bounds.min())

    def wave(
        self, popped: torch.Tensor | None, evaluated: torch.Tensor | None, effective: torch.Tensor | None,
        proved: list[bool] | None, frontier_lower_bound: float | None,
    ) -> None:
        if self._pending is not None:
            raise ValueError("previous observer wave has no trace row")
        popped_rows, evaluated_rows, effective_rows = (
            t.tolist() if t is not None else [] for t in (popped, evaluated, effective)
        )
        if not len(popped_rows) == len(evaluated_rows) == len(effective_rows) == len(proved or []):
            raise ValueError("incomplete wave bounds")
        best = max(evaluated_rows, default=None)
        worst = min(evaluated_rows, default=None)
        if best is not None and worst is not None:
            self.best = best if self.best is None else max(self.best, best)
            self.worst = worst if self.worst is None else min(self.worst, worst)
        for bound, done in zip(effective_rows, proved or [], strict=True):
            if done:
                self.proved_min = bound if self.proved_min is None else min(self.proved_min, bound)
        self.global_lb = min((value for value in (frontier_lower_bound, self.proved_min)
                              if value is not None), default=None)
        self._pending = {
            "popped_lower_bounds": popped_rows,
            "evaluated_lower_bounds": evaluated_rows,
            "effective_lower_bounds": effective_rows,
            "best_lower_bound": best,
            "worst_lower_bound": worst,
            "global_lower_bound": self.global_lb,
            "frontier_lower_bound": frontier_lower_bound,
        }

    def append(self, row: dict[str, Json]) -> None:
        wave = self._pending
        if wave is None:
            # A trace may also be passed without a BoundObserver.
            super().append(row)
            return
        evaluated = wave["evaluated_lower_bounds"]
        if not isinstance(evaluated, list) or (evaluated and len(evaluated) != row["K"]):
            raise ValueError("wave bounds and trace lane count differ")
        self._pending = None
        super().append({**row, **wave})

    def summary(self, result: VerifyResult) -> Json:
        # Early exits before a dual solve have no lower bound to report.
        if self._pending is not None:
            raise ValueError("unpaired observer wave")
        root = self.root_lb
        return _hex_floats({
            "root_lower_bound": root,
            "global_lower_bound": self.global_lb if self else root,
            "best_lower_bound": self.best if self.best is not None else root,
            "worst_lower_bound": self.worst if self.worst is not None else root,
        })


def _byte_counts(fields: dict[str, Json]) -> dict[str, Json]:
    return {key: value for key, value in fields.items() if "bytes" in key}


def _run(root: Path, args: argparse.Namespace) -> int:
    # Direct script execution has imported no ACT modules yet. With -m, the
    # active package is already selected and cannot be replaced in-process.
    if root != SOURCE_ROOT and "act" in sys.modules:
        log.error("Use direct script execution with --act-root for a different checkout.")
        return 2
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True

    import act
    import torch

    from act.back_end.bab import bab
    from act.back_end.net_factory import NetFactory
    from act.back_end.serialization.serialization import load_net_from_file
    from act.back_end.solver.solver_dual import DualSolver
    from act.back_end.verifier import slice_net_to_sample
    from act.config.config import BaBConfig, BackendConfig, DualConfig, load_bab_presets
    from act.util.device_manager import initialize_device
    from act.util.path_config import get_examples_nets_dir

    if act.__file__ is None or not Path(act.__file__).resolve().is_relative_to(root / "act"):
        log.error(f"ACT did not import from {root}")
        return 2
    initialize_device(args.device, args.dtype)
    torch.set_num_threads(1)
    if args.device == "cpu":
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    presets = load_bab_presets()
    presets.setdefault("climb_plain", presets["climb_refined"] | PLAIN_OVERRIDES)
    selected_presets = (args.config,) if args.config else PRESETS
    if any(name not in presets for name in selected_presets):
        log.error(f"Unknown BaB preset: {args.config}")
        return 2
    overrides = dict(args.set)
    dual = DualConfig(n_iters=12)
    log.info(f"ACT checkout: {root}")
    with TemporaryDirectory(prefix="act-climb-ab-") as directory:
        factory = NetFactory(BackendConfig.from_yaml().generation.net_factory,
                             output_dir=directory, write_manifest=False)
        nets = [(f"random_mlp_{seed}", _random_mlp(factory, seed)) for seed in MLPS
                if not args.net or f"random_mlp_{seed}" in args.net]
        nets_dir = Path(get_examples_nets_dir())
        nets += [(name, slice_net_to_sample(load_net_from_file(
            str(nets_dir / f"{name}.json"), target_device=args.device,
        ), 0)) for name in NETS if not args.net or name in args.net]
        if not args.net or "layer_testing_climb_running" in args.net:
            nets.append(("layer_testing_climb_running", _running_example(factory)))
        count = branched_random = 0
        seed_shapes = {}
        for name, net in nets:
            params = bab.get_assert_layer(net).params
            original_d, original_thresholds = params["d"], params["thresholds"]
            offsets = (0.0, -0.08, 0.08) if name != "layer_testing_climb_running" else (0.0, -1e-4, 0.02)
            for variant, offset in enumerate(offsets):
                params["d"] = original_d + offset
                params["thresholds"] = original_thresholds + offset
                for preset in selected_presets:
                    torch.manual_seed(42)
                    random.seed(42)
                    config = BaBConfig(**(presets[preset] | {"max_nodes": 24, "max_depth": 8} | overrides))
                    trace = _BoundTrace()
                    result = bab.verify_bab_batched(net, DualSolver, config, max_batch_size=args.batch_size,
                                                    time_budget_s=600, dual_config=dual, trace=trace,
                                                    bound_observer=trace)
                    meta = result.metadata or {}
                    if meta.get("exhausted_budget_time"):
                        log.error(f"Time budget affected {name}/{variant}/{preset}")
                        return 1
                    branched_random += int(
                        name.startswith("random_mlp_") and any(row["branched"] for row in trace)
                    )
                    if name.startswith("random_mlp_") and variant == 0 and preset == "climb_plain":
                        seed_shapes[name] = tuple(
                            (row["K"], row["branched"], row["pruned_unsat"]) for row in trace
                        )
                    record = {
                        "thresholds": _hex_floats(params["d"].tolist()),
                        "verdict": result.status.name,
                        "bounds": trace.summary(result),
                        "metadata": _behavior(meta),
                        "trace": [_behavior(row) for row in trace],
                        "byte_counts": {"metadata": _byte_counts(meta),
                                        "trace": [_byte_counts(row) for row in trace]},
                    }
                    (out / f"{name}__{variant}__{preset}.json").write_text(
                        json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8",
                    )
                    count += 1
    log.info(f"Runs: {count}; branching random MLP runs: {branched_random}")
    if args.net or "climb_plain" not in selected_presets:
        return 0
    distinct = len(set(seed_shapes.values()))
    log.info(f"Distinct branching shapes: {distinct}/{len(MLPS)} (climb_plain, threshold 0)")
    for name, shape in seed_shapes.items():
        log.info(f"{name}: {shape}")
    return 0 if distinct >= 4 and all(any(b for _, b, _ in s) for s in seed_shapes.values()) else 1


def _differences(
    a: Json, b: Json, path: str, missing: set[str], ignored: frozenset[str],
) -> str | None:
    if isinstance(a, dict) and isinstance(b, dict):
        for side, own, other in (("A", a, b), ("B", b, a)):
            missing.update(f"{side} only: {path}.{key}" for key in own.keys() - other.keys() - ignored)
        for key in sorted(a.keys() & b.keys() - ignored):
            if diff := _differences(a[key], b[key], f"{path}.{key}", missing, ignored):
                return diff
        return None
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            if diff := _differences(left, right, f"{path}[{i}]", missing, ignored):
                return diff
        return None
    equal = type(a) is type(b) and (a.hex() == b.hex() if isinstance(a, float)
                                    and isinstance(b, float) else a == b)
    return None if equal else f"{path}: {a!r} != {b!r}"


def _compare(a: Path, b: Path, ignored: frozenset[str]) -> int:
    names_a = {path.name for path in a.glob("*.json")}
    names_b = {path.name for path in b.glob("*.json")}
    if not names_a or names_a != names_b:
        print(f"Run inventory differs or is empty: A only {sorted(names_a - names_b)}; "
              f"B only {sorted(names_b - names_a)}")
        return 1
    missing: set[str] = set()
    for name in sorted(names_a):
        left = json.loads((a / name).read_text(encoding="utf-8"))
        right = json.loads((b / name).read_text(encoding="utf-8"))
        del left["byte_counts"], right["byte_counts"]
        # Report each extra field once instead of repeating it for every wave.
        keys: set[str] = set()
        diff = _differences(left, right, "$", keys, ignored)
        missing.update(re.sub(r"\[\d+\]", "[]", key) for key in keys)
        if diff:
            print(f"{name}: {diff}")
            break
    for key in sorted(missing):
        print(key)
    for key in sorted(ignored):
        print(f"Ignored: {key}")
    if diff or missing:
        if not diff:
            print("NOT IDENTICAL: fields present on one side only")
        return 1
    print("IDENTICAL")
    return 0


def _override(raw: str) -> tuple[str, Json]:
    """Parse a BaBConfig override with JSON booleans and numbers."""
    name, sep, text = raw.partition("=")
    if not sep or not name or not text:
        raise argparse.ArgumentTypeError("expected FIELD=VALUE")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = text
    if isinstance(value, (list, dict)):
        raise argparse.ArgumentTypeError("expected a scalar configuration value")
    return name, value


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--act-root", type=Path, default=SOURCE_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--config", help="run just this BaB preset")
    run.add_argument("--set", action="append", type=_override, default=[], metavar="FIELD=VALUE")
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    run.add_argument("--net", action="append", choices=(
        *NETS, *(f"random_mlp_{seed}" for seed in MLPS), "layer_testing_climb_running",
    ))
    run.add_argument("--batch-size", type=int, default=4)
    compare = sub.add_parser("compare")
    compare.add_argument("a", type=Path)
    compare.add_argument("b", type=Path)
    compare.add_argument("--ignore", action="append", default=[], metavar="KEY",
                         help="skip this field wherever it occurs, e.g. a counter a variant removes")
    args = parser.parse_args()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    if args.command == "run":
        return _run(args.act_root.resolve(), args)
    return _compare(args.a, args.b, frozenset(args.ignore))


if __name__ == "__main__":
    raise SystemExit(_main())

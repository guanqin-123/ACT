#!/usr/bin/env python3
"""ACT VNN-COMP 2026 single-instance runner.

Wraps the ACT pipeline (arbitrary onnx+vnnlib load, ACTFuzzer mutation pre-attack for
FALSIFICATION, dual_alpha_eta BaB for CERTIFICATION) and emits the VNN-COMP result contract:

    line 1 : unsat | sat | timeout | unknown
    if sat : lines 2+ = the counterexample as a VNNLIB 2.0 command-line assignment
             (per-variable ``<name> <dtype> [shape]`` header + row-major values;
             see vnnlib_parser.write_vnncomp_result).

Invoked by run_instance.sh as:

    python act_run_instance.py <onnx> <vnnlib> <results_file> <timeout_s> [opts]

main() parses the CLI arguments; run_vnncomp_instance() orchestrates the single-instance
flow: onnx+vnnlib load, ACTFuzzer PGD pre-attack (FALSIFY), auto/escalation dual BaB
(CERTIFY), disjunct aggregation, and VNN-COMP result emission.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import logging
import os
import sys
import time
import traceback
from pathlib import Path

# This runner lives in <repo>/vnncomp/; the repo root (which holds the `act`
# package) is one level up. Put it on sys.path so `import act` resolves without
# an editable install.
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import torch

from act.config.config import VALID_CLIMB_RELATIONS, VNNCOMP_CLIMB_PRESETS
from act.util.device_manager import initialize_device

# Progress lines on stderr ([env], [bab], [witness], ...); main() prints the bare message,
# the format the benchmark scripts parse.
log = logging.getLogger("act.vnncomp.runner")


def run_vnncomp_instance(args) -> None:
    cuda_ok = torch.cuda.is_available()
    log.info(f"[env] torch={torch.__version__} cuda_build={torch.version.cuda} "
             f"cuda_available={cuda_ok} "
             f"device_count={torch.cuda.device_count()} resolved_device={args.device}")
    if not cuda_ok:
        log.warning("[env] WARNING: running on CPU - expect timeouts. torch cannot see a GPU; "
                    "check the NVIDIA driver (nvidia-smi must work).")

    t0 = time.monotonic()
    initialize_device(args.device, args.dtype)

    from act.back_end.bab.bab import verify_bab_batched
    from act.back_end.verifier import verify_once
    from act.util.counterexample import clear_violation_check_module_cache, concrete_forward
    from act.config.config import build_vnncomp_bab_config
    from act.back_end.solver.solver_torchlp import TorchLPSolver
    from act.front_end.vnnlib_loader.data_model_loader import load_vnncomp_instance
    from act.front_end.vnnlib_loader.vnnlib_parser import (
        extract_vnnlib_2_io_decls, write_vnncomp_result)
    from act.pipeline.fuzzing.actfuzzer import pgd_preattack
    from act.pipeline.verification.instance import DisjunctResults, convert_model
    from act.util.stats import VerifyStatus

    def remaining() -> float:
        return args.timeout - (time.monotonic() - t0) - args.margin

    instance = load_vnncomp_instance(args.onnx, args.vnnlib, merge_relus=True)
    raw_model = instance.raw_model
    param = next(raw_model.parameters(), None)
    io_decls = extract_vnnlib_2_io_decls(args.vnnlib)

    input_dim = int(instance.inputs[0].tensor.numel()) if instance.inputs else 0
    low_dim = 0 < input_dim <= args.input_split_dims
    if low_dim:
        log.info(f"[profile] input_dim={input_dim} <= {args.input_split_dims}: "
                 f"input-split BaB with per-node bound recompute")

    def raw_forward(x):
        ref = instance.inputs[0].tensor if instance.inputs else None
        if ref is not None and x.numel() == ref.numel() and x.shape != ref.shape:
            x = x.reshape(ref.shape)
        if param is not None:
            x = x.to(device=param.device, dtype=param.dtype)
        with torch.no_grad():
            return raw_model(x)

    if instance.merged_relus:
        log.info(f"[merge] fused {instance.merged_relus} split-ReLU neurons")

    wrapped_models = list(instance.models)
    n_models = len(wrapped_models)

    def lane_box(wrapped) -> tuple[torch.Tensor, torch.Tensor]:
        """Input box of every spec lane of a synthesized model: ``[lanes, *input_shape]``."""
        spec = wrapped.input_spec.spec
        return spec.lb, spec.ub

    def write_sat(x: torch.Tensor) -> None:
        if io_decls is None:
            raise RuntimeError(
                f"Cannot write a counterexample because {args.vnnlib!r} has no VNNLIB 2.0 I/O declarations"
            )
        from vnncomp.witness_check import check_witness

        # Publish only a witness that, read back from the file, lies in the original box and
        # violates the original property on the model converted directly from the ONNX file.
        draft = Path(f"{args.output}.witness")
        write_vnncomp_result(draft, "sat", x=x, y=raw_forward(x),
                             in_decl=io_decls[0], out_decl=io_decls[1])
        valid, details = check_witness(draft, Path(args.vnnlib), io_decls[0], io_decls[1], raw_forward)
        log.info(f"[witness] valid={valid} {details}")
        if valid:
            os.replace(draft, args.output)
        else:
            draft.unlink(missing_ok=True)
            write_vnncomp_result(args.output, "unknown")

    if args.fuzzing_seconds > 0 and remaining() > 1.0:
        per_model_fuzz = min(args.fuzzing_seconds, remaining() / n_models)
        for wm, seeds in zip(wrapped_models, instance.seeds):
            if remaining() <= 1.0:
                break
            budget = min(per_model_fuzz, remaining())
            if args.attack == "pgd":
                from act.pipeline.fuzzing.batched_pgd import PGDOptions, batched_pgd

                started = time.monotonic()
                ce = batched_pgd(wm, PGDOptions(args.attack_steps, args.attack_restarts),
                                 started + budget)
                log.info(f"[pgd] elapsed_s={time.monotonic() - started:.3f} witness={ce is not None}")
            else:
                if torch.equal(*lane_box(wm)):
                    # Every lane is one point: verification checks it.
                    continue
                ce, _ = pgd_preattack(
                    wm, seeds, min(per_model_fuzz, remaining()), args.fuzzing_scale
                )
            if ce is not None:
                write_sat(ce.input if hasattr(ce, "input") else ce)
                return

    if remaining() <= 1.0:
        write_vnncomp_result(args.output, "timeout")
        return

    def _verify_wrapped(wrapped, deadline):
        """Auto/escalation BaB flow on ONE disjunct model, capped at ``deadline``
        (wall-clock). When n_models == 1, deadline is set just past the global
        margin deadline so budget_left() == remaining() and this path is
        byte-identical to the original single-model logic."""
        net = convert_model(wrapped)
        if lane_box(wrapped)[0].shape[0] > 1:
            # verify_bab_batched takes one root lane; a multi-lane disjunct (e.g. the
            # enumerated cases of integer-cast inputs) gets the one-shot bound and the
            # concrete center check on every lane.
            return tuple(verify_once(net, model_fn=lambda x: concrete_forward(net, x)))

        def budget_left():
            return min(remaining(), deadline - time.monotonic())

        def _verify(tier, budget):
            cfg, dual_cfg = build_vnncomp_bab_config(args.config, llm_backend=args.llm_backend, llm_model=args.llm_model,
                                                       llm_timeout=args.llm_timeout, solver_tier=tier)
            cfg.child_n_iters = args.child_n_iters
            cfg.root_warm_n_iters = args.root_warm_n_iters
            cfg.frontier_mem_safety = args.frontier_mem_safety
            if args.branching is not None:
                cfg.branching_method = args.branching
            cfg.frontier_lane_window = args.frontier_lane_window
            if args.no_frontier_offload:
                cfg.frontier_offload = False
            if args.spec_row_lanes:
                cfg = replace(cfg, spec_row_lanes=True)
            if args.root_refine_iters is not None:
                cfg.intermediate_refine_iters = args.root_refine_iters
            if args.presolve_n_iters is not None:
                dual_cfg.n_iters = args.presolve_n_iters
            dual_cfg.fast_kernels = args.fast_kernels
            dual_cfg.interval_conv = args.interval_conv
            dual_cfg.stop_when_verified = args.stop_when_verified
            dual_cfg.cuda_graph = args.cuda_graph
            if args.climb_relations is not None:
                cfg.climb_relations = args.climb_relations
            if low_dim:
                # Low-dim regime (ACAS Xu-style): bisect the input domain and recompute
                # every child's intermediate bounds on its own sub-box. Neuron splits and
                # frozen root bounds - the large-net defaults - certify nothing here: the
                # branching gain of an input split lives entirely in the recomputed
                # intermediate relaxations. Uncapped frontier, since any eviction makes
                # certification permanently impossible for the run.
                cfg.branching_method = "width"
                cfg.multi_split_levels = 1
                cfg.root_bounds_reuse = "none"
                cfg.intermediate_refine = "none"
                cfg.frontier_cap = 0
            clear_violation_check_module_cache()
            res = verify_bab_batched(net, solver_factory=TorchLPSolver, config=cfg,
                                     max_batch_size=args.max_batch_size, time_budget_s=max(1.0, budget),
                                     dual_config=dual_cfg)
            summary = {key: res.metadata[key] for key in (
                "nodes", "resolved_by", "reason", "max_wave_lanes", "multi_split_k_used",
                "peak_cuda_allocated_bytes", "oom_failures", "oom_retries",
            ) if key in res.metadata}
            log.info(f"[bab] tier={tier} status={res.status.name} {summary}")
            return res

        if args.solver_tier == "auto":
            if low_dim:
                # With input splits + per-node recompute, the cheap one-shot 'dual'
                # bound is the workhorse (ACAS Xu prop_1 certifies in ~0.1s / 500
                # nodes vs 17s with alpha+eta); escalate only if it can't close.
                res = _verify("dual", budget_left())
                if res.status not in (VerifyStatus.CERTIFIED, VerifyStatus.FALSIFIED) and budget_left() > 1.0:
                    res = _verify("dual_alpha_eta", budget_left())
            else:
                # The one-shot 'dual' bound certifies tight nets (e.g. ViT attention) at the
                # root in ~0.2s; escalate to the iterative alpha+eta tier + BaB only if
                # still UNKNOWN.
                res = _verify("dual", min(budget_left(), 15.0))
                if res.status not in (VerifyStatus.CERTIFIED, VerifyStatus.FALSIFIED) and budget_left() > 1.0:
                    res = _verify("dual_alpha_eta", budget_left())
        else:
            res = _verify(args.solver_tier, budget_left())
        return res

    aggregate = DisjunctResults(n_models)
    deadline = time.monotonic() + remaining()
    for index, budget in aggregate.pending(deadline):
        assert budget is not None
        if remaining() <= 1.0:
            break
        res = _verify_wrapped(wrapped_models[index], time.monotonic() + budget)
        aggregate.record(res if isinstance(res, tuple) else (res,))
        if aggregate.counterexample is not None:
            break

    if aggregate.verdict == "sat":
        falsified_ce = aggregate.counterexample
        assert falsified_ce is not None
        write_sat(falsified_ce)
    else:
        write_vnncomp_result(args.output, aggregate.verdict)


def main() -> int:
    ap = argparse.ArgumentParser(description="ACT VNN-COMP 2026 single-instance runner")
    ap.add_argument("onnx")
    ap.add_argument("vnnlib")
    ap.add_argument("output")
    ap.add_argument("timeout", type=float)
    ap.add_argument("--config", default="gain", choices=["fsb", "babsr", "gain", "gain+llm", *VNNCOMP_CLIMB_PRESETS])
    ap.add_argument("--branching", choices=["kfsb"], help="Override the preset's branching method")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--fuzzing-seconds", type=float, default=10.0,
                    help="pre-attack time limit in seconds for either attack (0 disables)")
    ap.add_argument("--fuzzing-scale", type=float, default=0.5)
    ap.add_argument("--attack", choices=["fuzzer", "pgd"], default="fuzzer",
                    help="pre-attack: legacy fuzzer (default) or batched CUDA PGD")
    ap.add_argument("--attack-steps", type=int, default=100, help="PGD gradient updates")
    ap.add_argument("--attack-restarts", type=int, default=10,
                    help="PGD uniform starts in addition to the centre")
    ap.add_argument("--max-batch-size", default="auto",
                    help="int or 'auto' (net/GPU-aware, avoids OOM)")
    ap.add_argument("--margin", type=float, default=5.0,
                    help="seconds reserved before the harness kill (timeout+60)")
    ap.add_argument("--llm-backend", default="openrouter")
    ap.add_argument("--llm-model", default="google/gemini-2.5-flash-lite")
    ap.add_argument("--llm-timeout", type=float, default=30.0,
                    help="per-call LLM wall-clock cap; a slower reply falls back to baseline")
    ap.add_argument("--solver-tier", default="auto",
                    choices=["auto", "lp", "dual", "dual_alpha", "dual_alpha_eta"],
                    help="'auto' = cheap one-shot 'dual' bound, then escalate to 'dual_alpha_eta'")
    ap.add_argument("--frontier-mem-safety", type=float, default=0.0,
                    help="CUDA memory fraction for the BaB memory planner, which sizes K from "
                         "measured per-lane bytes and halves K after an OOM; 0 disables it")
    ap.add_argument("--frontier-lane-window", type=int, default=0,
                    help="recent waves whose measured bytes per lane size K under the memory "
                         "planner; 0 keeps the maximum over every wave")
    ap.add_argument("--no-frontier-offload", action="store_true",
                    help="keep the BaB frontier on the GPU: under memory pressure the planner "
                         "drops warm optimizer state instead of moving the frontier to host memory")
    ap.add_argument("--spec-row-lanes", action="store_true",
                    help="one BaB lane per spec row left unproven at the root; needs a "
                         "configuration without CLIMB, e.g. --config babsr")
    ap.add_argument("--child-n-iters", type=int, default=0,
                    help="alpha/eta iterations on all-child BaB batches; 0 uses the tier's n_iters")
    ap.add_argument("--root-warm-n-iters", type=int, default=0,
                    help="alpha/eta iterations when the root re-solve resumes from the root "
                         "presolve; 0 uses the tier's n_iters")
    ap.add_argument("--climb-relations", choices=VALID_CLIMB_RELATIONS,
                    help="CLIMB relation cache: root-proved orderings between unstable ReLUs of one "
                         "layer, used as cores and/or as a lambda term in every bound; only with a "
                         "CLIMB --config; default keeps that configuration's setting")
    ap.add_argument("--stop-when-verified", action="store_true",
                    help="stop alpha/eta optimization once every lane is certified")
    ap.add_argument("--root-refine-iters", type=int, default=None,
                    help="Adam iterations per root refinement chunk of intermediate bounds; "
                         "default keeps the configuration's value (20)")
    ap.add_argument("--presolve-n-iters", type=int, default=None,
                    help="alpha/eta iterations of the root presolve (the dual tier's n_iters); "
                         "default keeps the runner profile's value (100)")
    ap.add_argument("--fast-kernels", action="store_true",
                    help="fast kernel policy for the bound passes (act/back_end/dual_tf/kernels.py)")
    ap.add_argument("--interval-conv", action="store_true",
                    help="Triton interval Conv2D in the forward bound pass, rounded outward (CUDA)")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="replay fixed-bound alpha/eta optimization on CUDA")
    ap.add_argument("--input-split-dims", type=int, default=10,
                    help="input dimension threshold at or below which BaB switches to "
                         "input-domain splitting with full per-node bound recomputation "
                         "(the ACAS Xu regime); 0 disables the profile")
    args = ap.parse_args()
    if args.timeout <= 0:
        ap.error("timeout must be greater than zero")
    if args.attack_steps <= 0 or args.attack_restarts < 0:
        ap.error("--attack-steps must be positive and --attack-restarts non-negative")
    if args.margin < 0:
        ap.error("--margin must be non-negative")
    if args.climb_relations is not None and args.config not in VNNCOMP_CLIMB_PRESETS:
        ap.error("--climb-relations requires --config " + " or ".join(VNNCOMP_CLIMB_PRESETS))
    if args.config in VNNCOMP_CLIMB_PRESETS:
        # CLIMB certificates come from the optimized alpha/eta tier only.
        if args.solver_tier not in ("auto", "dual_alpha_eta"):
            ap.error(f"--config {args.config} requires --solver-tier auto or dual_alpha_eta")
        args.solver_tier = "dual_alpha_eta"
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        run_vnncomp_instance(args)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        from act.front_end.vnnlib_loader.vnnlib_parser import write_vnncomp_result

        write_vnncomp_result(args.output, "unknown")
        return 1
    return 0


if __name__ == "__main__":
    exit_code = main()
    # The harness times the whole process. Once the result file is closed,
    # interpreter and CUDA teardown only add time (10.5 s on CIFAR100_resnet_large
    # prop_idx_9084, 1.3 s on a medium net), so leave right after flushing.
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)

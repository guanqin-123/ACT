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
import json
import signal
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

_START = time.monotonic()
if __name__ == "__main__" and hasattr(signal, "setitimer"):
    signal.setitimer(signal.ITIMER_REAL, 99.8)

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

    t0 = _START if __name__ == "__main__" else time.monotonic()
    initialize_device(args.device, args.dtype)
    allocator_bytes = None
    if args.device == "cuda":
        from act.back_end.bab.frontier_memory import configure_cuda_allocator
        allocator_bytes = configure_cuda_allocator(getattr(args, "cuda_memory_mib", None))
        if allocator_bytes is not None:
            log.info("[memory] CUDA allocator limit %.1f MiB", allocator_bytes / 2**20)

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

    if getattr(args, "vision_root", False):
        # Keep a fail-closed result even if the hard process timer interrupts
        # the root check. Pinned graphs never fall back to an unchecked path.
        write_vnncomp_result(args.output, "unknown")
        from vnncomp.vision_root import try_vision_root
        verdict = try_vision_root(args.onnx, args.vnnlib, args.device,
                                  deadline=t0 + args.timeout - args.margin)
        if not remaining() > 0:
            log.info("[vision-root] budget expired")
            return
        if verdict is not None:
            if verdict == "unsat":
                write_vnncomp_result(args.output, "unsat")
                if not remaining() > 0:
                    write_vnncomp_result(args.output, "unknown")
                    return
            log.info("[vision-root] status=%s elapsed_s=%.4f", verdict, time.monotonic()-t0)
            return
        log.info("[vision-root] unrecognized graph, using the general pipeline")

    instance = load_vnncomp_instance(args.onnx, args.vnnlib, merge_relus=True)
    raw_model = instance.raw_model
    param = next(raw_model.parameters(), None)
    if param is None:
        param = next((b for b in raw_model.buffers() if b.is_floating_point()), None)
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

    def write_sat(x: torch.Tensor) -> bool:
        from vnncomp.case_witness import prepare_case_witness
        from vnncomp.onnx_replay import exact_assignment, inside_box, original_forward
        from vnncomp.witness_check import check_witness, original_property

        # Validation failures leave no publishable assignment. Keep the original
        # ONNX result in the assignment even for lifted verification models.
        draft = Path(f"{args.output}.witness")
        write_vnncomp_result(args.output, "unknown")
        try:
            if io_decls is None:
                from vnncomp.dense_witness import write_dense_witness
                write_dense_witness(draft, args.onnx, args.vnnlib, x, input_dim, raw_forward)
                log.info("[witness] valid=True dense multi-input")
                log.info("[onnx-replay] valid=True dense multi-input")
                os.replace(draft, args.output)
                return True
            spec = Path(args.vnnlib)
            x, forward = prepare_case_witness(args.onnx, io_decls, x, input_dim, raw_forward)
            prop = original_property(spec.read_text(), *io_decls)
            x = inside_box(x, spec, io_decls, prop=prop)
            onnx_forward = original_forward(args.onnx, io_decls) if forward is raw_forward else forward
            exact_assignment(draft, io_decls, x, onnx_forward(x))
            valid, details = check_witness(draft, spec, *io_decls, forward, prop=prop)
            log.info(f"[witness] valid={valid} {details}")
            if not valid:
                return False
            valid, details = check_witness(draft, spec, *io_decls, onnx_forward,
                                           prop=prop, require_output_match=True)
            log.info(f"[onnx-replay] valid={valid} {details}")
            if valid:
                os.replace(draft, args.output)
            return valid
        except Exception as exc:
            log.info(f"[witness] valid=False {type(exc).__name__}: {exc}")
            return False
        finally:
            draft.unlink(missing_ok=True)

    if (getattr(args, "quantized_box_recovery", False) and io_decls is None
            and n_models == 1 and remaining() > 1.):
        # Candidate-only heuristic. On any miss the original disjunct and
        # the original box go through the ordinary verification pipeline.
        from act.back_end.solver.quantized_box import local_objective, recover_boxes
        from vnncomp.dense_witness import dense_predicate
        began = time.monotonic()
        try:
            predicate = dense_predicate(args.vnnlib)
            objective = None
            if predicate is not None:
                maximize, matches = predicate
                lo, hi = (t.reshape(1, -1) for t in lane_box(wrapped_models[0]))
                if lo.numel() == input_dim:
                    objective = local_objective(raw_model, lo, hi, maximize)
            if objective is not None:
                log.info("[qdq-box] quantizers=%d center_pre_q=%.7g", objective.quantizers,
                         objective.pre_quantization)
                for idx, x in enumerate(recover_boxes(raw_model, lo, hi, objective, maximize)):
                    if remaining() <= 1.:
                        break
                    value = raw_forward(x).item()
                    log.info("[qdq-box] candidate=%d converted=%.9g", idx, value)
                    if matches(value) and write_sat(x):
                        log.info("[qdq-box] replayed elapsed_s=%.4f peak_cuda_bytes=%d",
                                 time.monotonic()-began,
                                 torch.cuda.max_memory_allocated() if args.device == "cuda" else 0)
                        return
            del objective
        except (RuntimeError, ValueError, TypeError, ArithmeticError, NotImplementedError) as exc:
            log.info("[qdq-box] recovery unavailable (%s)", exc)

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
            if tier != "dual" and getattr(args, "quantized_affine", False):
                from act.back_end.dual_tf.tf_smooth import quantize_affine
                with quantize_affine():
                    return _verify_tier(tier, budget)
            return _verify_tier(tier, budget)

        def _verify_tier(tier, budget):
            cfg, dual_cfg = build_vnncomp_bab_config(args.config, llm_backend=args.llm_backend, llm_model=args.llm_model,
                                                       llm_timeout=args.llm_timeout, solver_tier=tier)
            for key in ("child_policy", "kfsb_top2", "kfsb_compact", "climb_probes", "climb_by_row",
                        "multi_bounds", "multi_dual", "phase_cuts", "recover_witness", "profile_search",
                        "phase_lp", "interval_root", "substitute", "screen_rows", "substitution_candidates",
                        "column_cuts", "pattern_pivot", "climb_lift_rows", "shifted_cuts", "expand_cuts",
                        "reuse_dual", "replay_prices", "bias_columns", "full_columns", "lane_columns"):
                setattr(cfg, key, getattr(args, key))
            if args.plain_root:
                cfg.root_bounds_reuse = "plain"
            cfg.child_n_iters = args.child_n_iters
            cfg.root_warm_n_iters = args.root_warm_n_iters
            cfg.frontier_mem_safety = args.frontier_mem_safety
            if allocator_bytes is not None:
                # The floor of eight can exceed an entire device on large
                # convolutional networks. One live lane must be admissible.
                cfg.auto_batch_floor = 1
                cfg.frontier_mem_safety = cfg.frontier_mem_safety or .8
                refine_cap = max(1, allocator_bytes // (64 * 2**20))
                cfg.intermediate_refine_max_tensor_mib = min(
                    cfg.intermediate_refine_max_tensor_mib or refine_cap, refine_cap)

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
            res = None
            screen_stats = {}
            if args.column_cuts and cfg.climb_by_row:
                cfg.climb_theta = .85
            if args.fast_root and not low_dim and tier == "dual_alpha_eta" and budget_left() > 3.:
                # The cheap pass proves the entire property or gives it back
                # untouched. Both passes share this instance's monotonic clock.
                quick = replace(cfg, intermediate_refine_iters=0, phase_lp=False,
                                recover_witness=False, root_screen_only=True, column_cuts=False, climb_lift_rows=False,
                                shifted_cuts=False, expand_cuts=False, reuse_dual=False, replay_prices=False,
                                bias_columns=False, full_columns=False, lane_columns=False,
                                substitution_candidates=128, max_nodes=min(cfg.max_nodes, 512),
                                presolve_time_fraction=0.)
                began = time.monotonic()
                res = verify_bab_batched(net, solver_factory=TorchLPSolver, config=quick,
                                         max_batch_size=args.max_batch_size,
                                         time_budget_s=max(0., min(budget_left(), budget, 15.)),
                                         dual_config=dual_cfg)
                screen_stats = dict(quick_nodes=res.metadata.get("nodes", 0),
                                    quick_s=round(time.monotonic() - began, 4))
                log.info("[root-screen] status=%s elapsed_s=%.4f nodes=%s", res.status.name,
                         time.monotonic()-began, res.metadata.get("nodes"))
                if res.status not in (VerifyStatus.CERTIFIED, VerifyStatus.FALSIFIED) and budget_left() > .5:
                    res = None
                    budget = max(0., min(budget_left(), budget - (time.monotonic()-began)))
                    clear_violation_check_module_cache()
            if res is None:
                res = verify_bab_batched(net, solver_factory=TorchLPSolver, config=cfg,
                                         max_batch_size=args.max_batch_size, time_budget_s=max(0., budget),
                                         dual_config=dual_cfg)
            if args.device == "cuda":
                res.metadata.setdefault("peak_cuda_allocated_bytes", torch.cuda.max_memory_allocated())
            summary = {key: res.metadata[key] for key in (
                "nodes", "substitution_nodes", "resolved_by", "reason", "max_wave_lanes", "multi_split_k_used",
                "peak_cuda_allocated_bytes", "oom_failures", "oom_retries",
                "column_pruned", "reserve_nodes", "reserve_pruned", "saved_bounds",
                "projected_out", "reused_rows", "warm_nodes", "expanded_rows", "substitution_s",
                "lane_nodes", "lane_pruned",
            ) if key in res.metadata}
            summary.update(screen_stats)
            if args.profile_search:
                log.info("[profile-json] " + json.dumps(res.metadata, default=str))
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
    ap.add_argument("--substitution-candidates", type=int, default=128,
                    help="maximum number of preactivation rows in the substitution basis")
    ap.add_argument("--child-policy", choices=["full", "shared", "adaptive"], default="full")
    for option, description in {
        "kfsb-top2": "probe two distinct candidates",
        "kfsb-compact": "reuse shared intervals during probes",
        "climb-probes": "apply certified phase exclusions from kFSB to the same parent's children",
        "climb-by-row": "isolate CLIMB libraries by original output row",
        "phase-cuts": "propagate certified two- and three-neuron implications",
        "multi-bounds": "project cached joint supports onto child intervals",
        "multi-dual": "add sparse joint ReLU cuts to the optimized dual",
        "plain-root": "reuse root bounds without split refresh",
        "screen-rows": "optimize only rows unresolved by the initial fixed dual pass",
        "interval-root": "seed backward refinement from cheap interval bounds",
        "substitute": "try affine residual substitution for open root rows",
        "phase-lp": "recover primal candidates from fixed ReLU patterns before root refinement",
        "pattern-pivot": "try nearby activation patterns after a near-tie in the root LP",
        "fast-root": "try fixed-slope intermediate bounds before full refinement",
        "climb-lift-rows": "replay partial activation proofs before bounding new children",
        "shifted-cuts": "share dual slack with unbranched preactivations",
        "expand-cuts": "widen the residual basis when a short first pass cannot close a row",
        "replay-prices": "inherit column price proposals with fresh child support checks",
        "bias-columns": "prioritize negative residual coefficients when expanding column cuts",
        "lane-columns": "split and replay residual columns independently in each live domain",
        "full-columns": "expand replay to all residual columns within the matrix budget",
        "reuse-dual": "start from projected sign tables and replay inherited column prices",
        "column-cuts": "allocate objective slack to correlated residual bounds",
        "quantized-affine": "propagate affine supports through quantizers on the iterative dual tier",
        "vision-root": "use certificate-gated root checks on pinned ViTs and diagnostic bounds on VGG16",
        "quantized-box-recovery": "propose candidates from a local affine model of scalar Q/DQ networks",
        "recover-witness": "recover feasible witnesses from dual iterates",
        "profile-search": "emit component timings and root rows",
        "onnx-replay": "compatibility flag, strict CPU ONNX replay is always enabled",
    }.items():
        ap.add_argument("--" + option, action="store_true", help=description)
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
                    help="seconds reserved inside the process budget")
    ap.add_argument("--llm-backend", default="openrouter")
    ap.add_argument("--llm-model", default="google/gemini-2.5-flash-lite")
    ap.add_argument("--llm-timeout", type=float, default=30.0,
                    help="per-call LLM wall-clock cap; a slower reply falls back to baseline")
    ap.add_argument("--solver-tier", default="auto",
                    choices=["auto", "lp", "dual", "dual_alpha", "dual_alpha_eta"],
                    help="'auto' = cheap one-shot 'dual' bound, then escalate to 'dual_alpha_eta'")
    ap.add_argument("--cuda-memory-mib", type=int, default=None,
                    help="PyTorch allocator ceiling in MiB. Default reserves half of shared memory on GB10")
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
    if not 0 < args.timeout <= 100:
        ap.error("timeout must be in (0, 100] seconds")
    if __name__ == "__main__" and hasattr(signal, "setitimer"):
        signal.setitimer(signal.ITIMER_REAL, max(.001, args.timeout - (time.monotonic() - _START) - .2))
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

#!/usr/bin/env python3
"""ACT VNN-COMP 2026 single-instance runner.

Run root proofs before loading the general disjunct solver. Candidate
generators and BaB share one deadline and one witness publication path.
Both the converted model and the original graph are checked when applicable.
SAT includes a VNN-LIB assignment. Other results are a single token.

Invoked by run_instance.sh with

    python act_run_instance.py <onnx> <vnnlib> <results_file> <timeout_s> [opts]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import time
import traceback
from dataclasses import fields, replace
from pathlib import Path
from typing import get_args, get_type_hints

# This runner lives in <repo>/vnncomp/; the repo root (which holds the `act`
# package) is one level up. Put it on sys.path so `import act` resolves without
# an editable install.
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

_START = time.monotonic()

from act.config.bab_options import RUNNER_FRONTIER_MEM_HELP
from act.config.config import (
    VALID_CLIMB_RELATIONS,
    VNNCOMP_CLIMB_PRESETS,
    BaBConfig,
    ConfigError,
    build_vnncomp_bab_config,
)
from vnncomp import run_evidence as evidence
from vnncomp.case_witness import WitnessReplay, read_witness_box
from vnncomp.case_witness import publish_token as _publish
from vnncomp.root_dispatch import ROUTES, VISION, State, dispatch

_MAX_SECONDS = 100.
_SEARCH_FIELDS = tuple(f for f in fields(BaBConfig) if "vnncomp" in f.metadata)


class _ResultPath(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        dest = Path(values).resolve()
        if dest in (Path(namespace.onnx).resolve(), Path(namespace.vnnlib).resolve()):
            parser.error("the result path must differ from the model and property")
        # Initialize before timeout validation and before importing torch.
        _publish(values, "unknown")
        setattr(namespace, self.dest, values)


def _solver_config(args, tier, *, allocator_bytes=None):
    """Apply search options together, before checking their prerequisites."""
    cfg, dual = build_vnncomp_bab_config(
        args.config, llm_backend=args.llm_backend, llm_model=args.llm_model,
        llm_timeout=args.llm_timeout, solver_tier=tier)
    for field in _SEARCH_FIELDS:
        setattr(cfg, field.name, getattr(args, field.name))
    if args.plain_root:
        cfg.root_bounds_reuse = "plain"
    if args.branching is not None:
        cfg.branching_method = args.branching
    if args.spec_row_lanes:
        cfg.spec_row_lanes = True
    if args.climb_relations is not None:
        cfg.climb_relations = args.climb_relations
    cfg.frontier_mem_safety = args.frontier_mem_safety
    cfg.validate()
    cfg.apply_allocator_limit(allocator_bytes)
    return cfg, dual


def _resolve_search(args):
    # Probe the most capable tier first so a valid optimized configuration
    # never fails inside the cheap, first pass of auto.
    tier = args.solver_tier
    cfg, _ = _solver_config(args, "dual_alpha_eta" if tier == "auto" else tier)
    optimized = cfg.requires_optimized_search() or args.config in VNNCOMP_CLIMB_PRESETS or args.fast_root
    if optimized:
        if tier not in ("auto", "dual_alpha_eta"):
            raise ConfigError("selected search requires --solver-tier auto or dual_alpha_eta")
        args.solver_tier = "dual_alpha_eta"
    # An explicit neuron search takes precedence over the default low-dim
    # heuristic. Reject an explicitly conflicting override.
    neuron = optimized or cfg.kfsb_top2 or cfg.kfsb_compact or args.branching is not None
    if args.input_split_dims is None:
        args.input_split_dims = 0 if neuron else 10
    elif args.input_split_dims < 0:
        raise ConfigError("--input-split-dims must be non-negative")
    elif neuron and args.input_split_dims > 0:
        raise ConfigError("neuron search conflicts with explicit input splitting, use --input-split-dims 0")


# Progress lines on stderr ([env], [bab], [witness], ...); main() prints the bare message,
# the format the benchmark scripts parse.
log = logging.getLogger("act.vnncomp.runner")


def _record_bab_result(result, device, *, stage="bab"):
    """Preserve both early exits and peaks from before the planner reset CUDA counters."""
    if device == "cuda":
        import torch

        result.metadata["peak_cuda_allocated_bytes"] = max(
            result.metadata.get("peak_cuda_allocated_bytes") or 0, torch.cuda.max_memory_allocated()
        )
    evidence.bound_result(result, stage=stage)


def _scalar_box_candidates(spec, decls, model, reference, deadline, *, original_box=None):
    """Screen small-box extrema in a single batch, without certifying any region."""
    import torch

    from act.back_end.solver.primal_recovery import box_vertices

    if original_box is None:
        original_box = read_witness_box(spec, decls)
    prop, endpoints = original_box
    vertices = box_vertices(*endpoints)
    if vertices is None or time.monotonic() >= deadline:
        return
    points = vertices.to(reference)
    with torch.no_grad():
        try:
            scores = model(points)
            if scores.numel() != len(points):
                raise ValueError("fixed batch output")
        except (RuntimeError, ValueError, IndexError):
            # Some graphs reshape to a literal batch of one. Evaluate each
            # point separately, still transferring scores only once.
            values = []
            for row in points.split(1):
                if time.monotonic() >= deadline:
                    return
                values.append(model(row).reshape(()))
            scores = torch.stack(values)
        scores = scores.flatten().tolist()
    for point, score in zip(vertices, scores, strict=True):
        if time.monotonic() >= deadline:
            return
        if math.isfinite(score) and prop.matches(point.tolist(), [score]):
            yield point.unsqueeze(0)


def _lane_box(wrapped):
    """Input bounds for all spec lanes of one synthesized model."""
    spec = wrapped.input_spec.spec
    return spec.lb, spec.ub


def _try_proposals(args, replay, wrapped_models, low_dim, remaining):
    """Try short proposal stages in order. Every miss preserves the original query."""
    raw_model, param = replay.model, replay.param
    io_decls, input_dim = replay.decls, replay.input_dim
    n_models = len(wrapped_models)
    if (low_dim and io_decls is not None and io_decls[0][2] == (1, input_dim)
            and math.prod(io_decls[1][2]) == 1 and param is not None and remaining() > 1.):
        try:
            until = time.monotonic() + min(2., .1 * remaining())
            points = _scalar_box_candidates(args.vnnlib, io_decls, raw_model, param, until,
                                            original_box=replay.original_box)
            if replay.publish_first(points, "box_vertex"):
                return True
        except (RuntimeError, TypeError, IndexError, ArithmeticError, ValueError) as exc:
            log.info("[box-vertex] proposal unavailable (%s)", exc)

    if getattr(args, "activation_vertices", False) and n_models == 1 and remaining() > 1.:
        from act.back_end.solver.activation_vertices import activation_vertices
        try:
            until = time.monotonic() + min(5., remaining() * .25)
            points = activation_vertices(raw_model, wrapped_models[0], until)
            if replay.publish_first(points, "activation_vertices"):
                return True
        except (AttributeError, IndexError, TypeError, RuntimeError, ArithmeticError, ValueError) as exc:
            log.info("[activation-vertices] proposal unavailable (%s)", exc)

    secant_seed = getattr(args, "joint_secant", False)
    if (getattr(args, "joint_lp", False) or secant_seed) and n_models == 1 and remaining() > 1.:
        from act.back_end.solver.joint_lp import joint_candidates
        try:
            until = time.monotonic() + min(20., remaining() * .5)
            points = joint_candidates(raw_model, wrapped_models[0], until, secant_seed=secant_seed)
            if replay.publish_first(points, "joint_secant" if secant_seed else "joint_lp"):
                return True
        except (ImportError, TypeError, RuntimeError, ArithmeticError, ValueError) as exc:
            log.info("[joint-lp] candidate recovery unavailable (%s)", exc)

    if (getattr(args, "quantized_box_recovery", False) and io_decls is None
            and n_models == 1 and remaining() > 1.):
        # Candidate-only heuristic. On any miss the original disjunct and
        # the original box go through the ordinary verification pipeline.
        import torch

        from act.back_end.solver.quantized_box import local_objective, recover_boxes
        from vnncomp.dense_witness import dense_predicate
        began = time.monotonic()
        try:
            predicate = dense_predicate(args.vnnlib)
            objective = None
            if predicate is not None:
                maximize, matches = predicate
                lo, hi = (t.reshape(1, -1) for t in _lane_box(wrapped_models[0]))
                if lo.numel() == input_dim:
                    objective = local_objective(raw_model, lo, hi, maximize)
            if objective is not None:
                log.info("[qdq-box] quantizers=%d center_pre_q=%.7g", objective.quantizers,
                         objective.pre_quantization)
                for idx, x in enumerate(recover_boxes(raw_model, lo, hi, objective, maximize)):
                    if remaining() <= 1.:
                        break
                    value = replay.raw_forward(x).item()
                    log.info("[qdq-box] candidate=%d converted=%.9g", idx, value)
                    if matches(value) and replay.publish(x, "quantized_box"):
                        log.info("[qdq-box] replayed elapsed_s=%.4f peak_cuda_bytes=%d",
                                 time.monotonic()-began,
                                 torch.cuda.max_memory_allocated() if args.device == "cuda" else 0)
                        return True
            del objective
        except (RuntimeError, ValueError, TypeError, ArithmeticError, NotImplementedError) as exc:
            log.info("[qdq-box] recovery unavailable (%s)", exc)
    return False


def _tier_options(args, tier, allocator_bytes, low_dim):
    """Apply the same input splitting and resource policy on each solver tier."""
    cfg, dual_cfg = _solver_config(args, tier, allocator_bytes=allocator_bytes)
    cfg.child_n_iters = args.child_n_iters
    cfg.root_warm_n_iters = args.root_warm_n_iters

    cfg.frontier_lane_window = args.frontier_lane_window
    if args.no_frontier_offload:
        cfg.frontier_offload = False
    if args.root_refine_iters is not None:
        cfg.intermediate_refine_iters = args.root_refine_iters
    if args.presolve_n_iters is not None:
        dual_cfg.n_iters = args.presolve_n_iters
    dual_cfg.fast_kernels = args.fast_kernels
    dual_cfg.interval_conv = args.interval_conv
    dual_cfg.stop_when_verified = args.stop_when_verified
    dual_cfg.cuda_graph = args.cuda_graph
    if low_dim:
        # Each input split needs fresh intermediate bounds on the smaller
        # box. Keep every open branch until certified or the deadline expires.
        cfg.branching_method = "width"
        cfg.multi_split_levels = 1
        cfg.root_bounds_reuse = "none"
        cfg.intermediate_refine = "none"
        cfg.frontier_cap = 0
    if args.column_cuts and cfg.climb_by_row:
        cfg.climb_theta = .85
    return cfg, dual_cfg


def _verify_wrapped(wrapped, args, low_dim, allocator_bytes, candidate_check, deadline):
    """Run one disjunct within its share of the single instance deadline."""
    from act.back_end.bab.bab import verify_bab_batched
    from act.back_end.solver.solver_torchlp import TorchLPSolver
    from act.back_end.verifier import verify_once
    from act.pipeline.verification.instance import convert_model
    from act.util.counterexample import (
        clear_violation_check_module_cache,
        concrete_forward,
    )
    from act.util.stats import VerifyStatus

    net = convert_model(wrapped)
    if _lane_box(wrapped)[0].shape[0] > 1:
        # verify_bab_batched takes one root lane; a multi-lane disjunct (e.g. the
        # enumerated cases of integer-cast inputs) gets the one-shot bound and the
        # concrete center check on every lane.
        results = tuple(verify_once(net, model_fn=lambda x: concrete_forward(net, x)))
        expected = _lane_box(wrapped)[0].shape[0]
        if len(results) != expected:
            raise RuntimeError(f"incomplete bound propagation over {expected} lanes")
        for result in results:
            evidence.bound_result(result, stage="verify_once")
        counts = {status.name: sum(r.status == status for r in results) for status in VerifyStatus}
        log.info("[multi-lane] rows=%d outcomes=%s", expected, counts)
        return results

    def budget_left():
        return deadline - time.monotonic()

    def _verify(tier, budget):
        if tier != "dual" and getattr(args, "quantized_affine", False):
            from act.back_end.dual_tf.tf_smooth import quantize_affine
            with quantize_affine():
                return _verify_tier(tier, budget)
        return _verify_tier(tier, budget)

    def _verify_tier(tier, budget):
        cfg, dual_cfg = _tier_options(args, tier, allocator_bytes, low_dim)
        clear_violation_check_module_cache()
        res = None
        screen_stats = {}
        if args.fast_root and not low_dim and tier == "dual_alpha_eta" and budget_left() > 3.:
            # The cheap pass proves the entire property or gives it back
            # untouched. Keep requested column cuts for rows that survive
            # fixed slopes. Both passes share this instance's clock.
            quick = replace(cfg, intermediate_refine_iters=0, phase_lp=False, pattern_pivot=False,
                            recover_witness=False, root_screen_only=True, climb_lift_rows=False,
                            shifted_cuts=False, expand_cuts=False, reuse_dual=False, replay_prices=False,
                            bias_columns=False, full_columns=False, lane_columns=False,
                            substitution_candidates=min(cfg.substitution_candidates, 128),
                            max_nodes=min(cfg.max_nodes, 512),
                            presolve_time_fraction=0.)
            began = time.monotonic()
            evidence.begin_bab(quick, dual_cfg, "root_screen")
            res = verify_bab_batched(net, solver_factory=TorchLPSolver, config=quick,
                                     max_batch_size=args.max_batch_size,
                                     time_budget_s=max(0., min(budget_left(), budget, 15.)),
                                     dual_config=dual_cfg)
            _record_bab_result(res, args.device, stage="root_screen")
            screen_stats = {
                "quick_nodes": res.metadata.get("nodes", 0),
                "quick_s": round(time.monotonic() - began, 4),
            }
            log.info("[root-screen] status=%s elapsed_s=%.4f nodes=%s", res.status.name,
                     time.monotonic()-began, res.metadata.get("nodes"))
            if res.status not in (VerifyStatus.CERTIFIED, VerifyStatus.FALSIFIED) and budget_left() > .5:
                res = None
                budget = max(0., min(budget_left(), budget - (time.monotonic()-began)))
                clear_violation_check_module_cache()
        if res is None:
            evidence.begin_bab(cfg, dual_cfg, "bab")
            res = verify_bab_batched(net, solver_factory=TorchLPSolver, config=cfg,
                                     max_batch_size=args.max_batch_size, time_budget_s=max(0., budget),
                                     dual_config=dual_cfg, candidate_check=candidate_check)
            _record_bab_result(res, args.device)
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

    if args.solver_tier != "auto":
        return _verify(args.solver_tier, budget_left())
    # Input splits recompute bounds per sub-box, so give the one-shot
    # tier the full budget there. Larger networks get a short first pass.
    first = _verify("dual", budget_left() if low_dim else min(budget_left(), 15.0))
    if (first.status in (VerifyStatus.CERTIFIED, VerifyStatus.FALSIFIED)
            or first.metadata.get("tier_independent_replay") or budget_left() <= 1.0):
        return first
    return _verify("dual_alpha_eta", budget_left())


def run_vnncomp_instance(args) -> None:
    import torch

    from act.util.device_manager import initialize_device, require_gradual_underflow

    cuda_ok = torch.cuda.is_available()
    log.info(f"[env] torch={torch.__version__} cuda_build={torch.version.cuda} "
             f"cuda_available={cuda_ok} "
             f"device_count={torch.cuda.device_count()} resolved_device={args.device}")
    if not cuda_ok:
        log.warning("[env] WARNING: running on CPU - expect timeouts. torch cannot see a GPU; "
                    "check the NVIDIA driver (nvidia-smi must work).")

    t0 = _START if __name__ == "__main__" else time.monotonic()
    initialize_device(args.device, args.dtype)
    try:
        require_gradual_underflow()
    except ArithmeticError as exc:
        log.error("[precision] %s", exc)
        evidence.attempt("runner", "precision", "rejected", str(exc))
        _publish(args.output, "unknown")
        return
    allocator_bytes = None
    if args.device == "cuda":
        from act.back_end.bab.frontier_memory import configure_cuda_allocator
        allocator_bytes = configure_cuda_allocator(getattr(args, "cuda_memory_mib", None))
        if allocator_bytes is not None:
            log.info("[memory] CUDA allocator limit %.1f MiB", allocator_bytes / 2**20)

    result_deadline = t0 + args.timeout - args.margin

    def remaining() -> float:
        return result_deadline - time.monotonic()

    root = dispatch(args, result_deadline, evidence.observe_root)
    if root.state is State.EXPIRED or remaining() <= 0:
        evidence.attempt("root", "publication", "timeout", "deadline")
        _publish(args.output, "unknown")
        return
    if root.state is State.UNKNOWN:
        _publish(args.output, "unknown")
        return
    if root.state is State.PROVED:
        _publish(args.output, "unsat", deadline=result_deadline)
        return
    root_candidate = root.candidate

    if getattr(args, "vision_root", False):
        # A recognized graph requires independent replay even when another
        # method proposed a candidate earlier. Only a miss can fall through.
        _publish(args.output, "unknown")
        vision = dispatch(args, result_deadline, evidence.observe_root, (VISION,))
        if vision.state is State.EXPIRED or remaining() <= 0:
            log.info("[vision-root] budget expired")
            return
        if vision.state is not State.CONTINUE:
            verdict = "unsat" if vision.state is State.PROVED else "unknown"
            if vision.state is State.PROVED:
                _publish(args.output, verdict, deadline=result_deadline)
                if remaining() <= 0:
                    _publish(args.output, "unknown")
                    return
            log.info("[vision-root] status=%s elapsed_s=%.4f", verdict, time.monotonic()-t0)
            return
        log.info("[vision-root] unrecognized graph, using the general pipeline")

    from act.front_end.vnnlib_loader.data_model_loader import load_vnncomp_instance
    from act.front_end.vnnlib_loader.vnnlib_parser import extract_vnnlib_2_io_decls
    from act.pipeline.verification.instance import DisjunctResults

    instance = load_vnncomp_instance(args.onnx, args.vnnlib, merge_relus=True)
    replay = WitnessReplay(instance, extract_vnnlib_2_io_decls(args.vnnlib), onnx=args.onnx,
                           spec=args.vnnlib, output=args.output, deadline=result_deadline)
    low_dim = 0 < replay.input_dim <= args.input_split_dims
    if low_dim:
        log.info("[profile] input_dim=%d <= %d: input-split BaB with per-node bound recompute",
                 replay.input_dim, args.input_split_dims)
    if instance.merged_relus:
        log.info(f"[merge] fused {instance.merged_relus} split-ReLU neurons")

    wrapped_models = list(instance.models)
    if root_candidate is not None and remaining() > 0 and replay.publish(root_candidate):
        return

    if _try_proposals(args, replay, wrapped_models, low_dim, remaining):
        return

    if args.fuzzing_seconds > 0 and remaining() > 1.0:
        per_model_fuzz = min(args.fuzzing_seconds, remaining() / len(wrapped_models))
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
                if torch.equal(*_lane_box(wm)):
                    # Every lane is one point: verification checks it.
                    continue
                from act.pipeline.fuzzing.actfuzzer import pgd_preattack

                ce, _ = pgd_preattack(
                    wm, seeds, min(per_model_fuzz, remaining()), args.fuzzing_scale
                )
            if ce is not None and replay.publish(ce.input if hasattr(ce, "input") else ce, args.attack):
                return

    if remaining() <= 1.0:
        _publish(args.output, "timeout")
        return

    aggregate = DisjunctResults(len(wrapped_models))
    for index, budget in aggregate.pending(result_deadline):
        assert budget is not None
        if remaining() <= 1.0:
            evidence.attempt("aggregation", "disjunct", "timeout", "deadline")
            break
        res = _verify_wrapped(wrapped_models[index], args, low_dim, allocator_bytes,
                              replay.candidate_check, min(result_deadline, time.monotonic() + budget))
        aggregate.record(res if isinstance(res, tuple) else (res,))
        if aggregate.counterexample is not None:
            break

    if aggregate.verdict == "sat":
        falsified_ce = aggregate.counterexample
        assert falsified_ce is not None
        replay.publish(falsified_ce)
    else:
        _publish(args.output, aggregate.verdict, deadline=result_deadline)


def main() -> int:
    ap = argparse.ArgumentParser(description="ACT VNN-COMP 2026 single-instance runner")
    ap.add_argument("onnx")
    ap.add_argument("vnnlib")
    ap.add_argument("output", action=_ResultPath)
    ap.add_argument("timeout", type=float)
    ap.add_argument("--config", default="gain", choices=["fsb", "babsr", "gain", "gain+llm", *VNNCOMP_CLIMB_PRESETS])
    annotations = get_type_hints(BaBConfig)
    for field in _SEARCH_FIELDS:
        annotation = annotations[field.name]
        flags = {"action": "store_true"} if annotation is bool else (
            {"choices": get_args(annotation)} if get_args(annotation) else {"type": annotation})
        ap.add_argument("--" + field.name.replace("_", "-"), default=field.default,
                        help=field.metadata["vnncomp"], **flags)
    for option, description in {
        "activation-vertices": "propose top-1 witnesses from box optima of local affine pieces",
        "joint-secant": "initialize joint LP witness recovery with axial secants (optional SciPy)",
        "joint-lp": "recover witness proposals from a joint output LP (optional SciPy)",
        **{route.flag: route.description for route in ROUTES},
        "plain-root": "reuse root bounds without split refresh",
        "fast-root": "try fixed-slope intermediate bounds before full refinement",
        "quantized-affine": "propagate affine supports through quantizers on the iterative dual tier",
        VISION.flag: VISION.description,
        "quantized-box-recovery": "propose candidates from a local affine model of scalar Q/DQ networks",
        "onnx-replay": "compatibility flag, strict CPU ONNX replay is always enabled",
    }.items():
        ap.add_argument("--" + option, action="store_true", help=description)
    ap.add_argument("--branching", choices=["kfsb"], help="Override the preset's branching method")
    ap.add_argument("--device", default=None,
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
    ap.add_argument("--frontier-mem-safety", type=float, default=BaBConfig.frontier_mem_safety,
                    help=RUNNER_FRONTIER_MEM_HELP)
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
                    help="Triton forward Conv2D and supported ConvTranspose2D with outward bounds (CUDA)")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="replay fixed-bound alpha/eta optimization on CUDA")
    ap.add_argument("--input-split-dims", type=int, default=None,
                    help="input dimension threshold at or below which BaB switches to "
                         "input-domain splitting with full per-node bound recomputation "
                         "(default 10, 0 for neuron search); 0 disables the profile")
    args = ap.parse_args()
    if not 0 < args.timeout <= _MAX_SECONDS:
        ap.error("timeout must be in (0, 100] seconds")
    if __name__ == "__main__" and hasattr(signal, "setitimer"):
        signal.setitimer(signal.ITIMER_REAL, max(.001, args.timeout - (time.monotonic() - _START) - .2))
    if args.attack_steps <= 0 or args.attack_restarts < 0:
        ap.error("--attack-steps must be positive and --attack-restarts non-negative")
    if not math.isfinite(args.margin) or args.margin < 0:
        ap.error("--margin must be finite and non-negative")
    if args.climb_relations is not None and args.config not in VNNCOMP_CLIMB_PRESETS:
        ap.error("--climb-relations requires --config " + " or ".join(VNNCOMP_CLIMB_PRESETS))
    try:
        _resolve_search(args)
    except ConfigError as exc:
        ap.error(str(exc))
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        if args.device is None:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        with evidence.capture(args):
            try:
                run_vnncomp_instance(args)
            # Reset the output before capture finalizes, including on interrupts.
            except BaseException as exc:  # noqa: BLE001
                evidence.attempt("runner", "execution", "failed", type(exc).__name__)
                traceback.print_exc(file=sys.stderr)
                _publish(args.output, "unknown")
                return 1
    # Device setup and evidence initialization can fail outside capture.
    except BaseException:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        _publish(args.output, "unknown")
        return 1
    return 0


if __name__ == "__main__":
    exit_code = main()
    # The harness times the whole process. The result and receipt are closed,
    # so flush logs and leave without waiting for interpreter and CUDA teardown.
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)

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
from dataclasses import fields, replace
from typing import get_args, get_type_hints
from tempfile import NamedTemporaryFile
import math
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

from vnncomp import run_evidence as evidence
from act.config.config import (
    BaBConfig, ConfigError, VALID_CLIMB_RELATIONS, VNNCOMP_CLIMB_PRESETS,
    build_vnncomp_bab_config,
)

_MAX_SECONDS = 100.
_SEARCH_FIELDS = tuple(f for f in fields(BaBConfig) if "vnncomp" in f.metadata)


def _publish(path, token, *, deadline=None):
    """Leave the previous complete token in place even if the watchdog fires."""
    path = Path(path)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        draft = Path(f.name)
        f.write(token + "\n")
    try:
        if deadline is None or time.monotonic() < deadline:
            os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


class _ResultPath(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        dest = Path(values).resolve()
        if dest in (Path(namespace.onnx).resolve(), Path(namespace.vnnlib).resolve()):
            parser.error("the result path must differ from the model and property")
        # Initialize before timeout validation and before importing torch.
        _publish(values, "unknown")
        setattr(namespace, self.dest, values)


def _solver_config(args, tier):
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
    cfg.validate()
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


def _structured_root(args, deadline):
    """Return a full proof or a primal candidate that still needs strict replay."""
    def call(fn, *values, **options):
        return evidence.root_call(fn, *values, until=deadline, **options)

    inputs = args.onnx, args.vnnlib, args.device
    if getattr(args, "scalar_root", False) and time.monotonic() < deadline:
        from vnncomp.scalar_root import braking_candidate, prove_scalar
        if call(prove_scalar, args.onnx, args.vnnlib, deadline):
            return True, None
        try:
            candidate = call(braking_candidate, args.onnx, args.vnnlib, deadline, outcome="candidate")
        except (ArithmeticError, ValueError, KeyError, OSError):
            candidate = None
        if candidate is not None:
            return False, candidate
    if getattr(args, "linear_root", False) and time.monotonic() < deadline:
        from vnncomp.linear_root import prove_linear
        if call(prove_linear, *inputs, deadline):
            return True, None
    if getattr(args, "power_root", False) and time.monotonic() < deadline:
        from vnncomp.power_root import prove_power, power_candidate
        candidate = call(power_candidate, *inputs, deadline, outcome="candidate")
        if candidate is not None:
            return False, candidate
        if call(prove_power, args.onnx, args.vnnlib, deadline, device=args.device):
            return True, None
    if getattr(args, "lyapunov_root", False) and time.monotonic() < deadline:
        from vnncomp.lyapunov_root import lyapunov_candidate, try_lyapunov_root
        if call(try_lyapunov_root, *inputs, deadline, outcome="status") == "unsat":
            return True, None
        candidate = call(lyapunov_candidate, *inputs, deadline, outcome="candidate")
        if candidate is not None:
            return False, candidate
    if getattr(args, "binary_root", False) and time.monotonic() < deadline:
        from vnncomp.binary_root import binary_root
        status, candidate = call(binary_root, *inputs, deadline, outcome="status_candidate")
        if status != "unknown":
            return status == "unsat", candidate
    if getattr(args, "hinge_root", False) and time.monotonic() < deadline:
        from vnncomp.hinge_root import prove_hinge
        if call(prove_hinge, *inputs, deadline):
            return True, None
    if getattr(args, "dense_cover", False) and time.monotonic() < deadline:
        from vnncomp.cora_root import prove_cora
        from vnncomp.split_root import prove_split
        # Both readers check the entire graph and the TOP1 formula. Only
        # one can accept a given graph (Gemm versus MatMul/Add).
        if call(prove_split, *inputs, deadline) or call(prove_cora, *inputs, deadline):
            return True, None
    if getattr(args, "generator_cover", False) and time.monotonic() < deadline:
        from vnncomp.generator_root import prove_generator
        if call(prove_generator, *inputs, deadline):
            return True, None
    if getattr(args, "coordinate_root", False) and time.monotonic() < deadline:
        from vnncomp.advisory_root import prove_advisory
        from vnncomp.paired_root import prove_coordinate
        if call(prove_coordinate, *inputs, deadline) or call(prove_advisory, *inputs, deadline):
            return True, None
    if getattr(args, "paired_root", False) and time.monotonic() < deadline:
        from vnncomp.paired_root import prove_paired
        if call(prove_paired, *inputs, deadline, on_candidate=getattr(args, "paired_candidate", None)):
            return True, None
    if getattr(args, "lattice_root", False) and time.monotonic() < deadline:
        from vnncomp.lattice_root import lattice_root
        certified, candidate = call(lattice_root, args.onnx, args.vnnlib, deadline, outcome="proof_candidate")
        if certified or candidate is not None:
            return certified, candidate
    if getattr(args, "affine_boxes", False) and time.monotonic() < deadline:
        from vnncomp.scalar_cnn_root import prove_scalar_cnn
        if call(prove_scalar_cnn, *inputs, deadline):
            return True, None
    if getattr(args, "normalized_root", False) and time.monotonic() < deadline:
        from vnncomp.normalized_root import prove_normalized
        if call(prove_normalized, *inputs):
            return True, None
        from vnncomp.cardinality_root import prove_cardinality
        if call(prove_cardinality, *inputs, deadline):
            return True, None
    return False, None


def run_vnncomp_instance(args) -> None:
    import torch
    from act.util.device_manager import initialize_device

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
    from act.back_end.solver.solver_torchlp import TorchLPSolver
    from act.front_end.vnnlib_loader.data_model_loader import load_vnncomp_instance
    from act.front_end.vnnlib_loader.vnnlib_parser import extract_vnnlib_2_io_decls
    from act.pipeline.fuzzing.actfuzzer import pgd_preattack
    from act.pipeline.verification.instance import DisjunctResults, convert_model
    from act.util.stats import VerifyStatus

    result_deadline = t0 + args.timeout - args.margin

    def remaining() -> float:
        return result_deadline - time.monotonic()

    certified, root_candidate = _structured_root(args, result_deadline)
    if remaining() <= 0:
        evidence.attempt("root", "publication", "timeout", "deadline")
        _publish(args.output, "unknown")
        return
    if certified:
        _publish(args.output, "unsat", deadline=result_deadline)
        return

    if getattr(args, "vision_root", False):
        # Keep a fail-closed result even if the hard process timer interrupts
        # the root check. Pinned graphs never fall back to an unchecked path.
        _publish(args.output, "unknown")
        from vnncomp.vision_root import try_vision_root
        verdict = evidence.root_call(try_vision_root, args.onnx, args.vnnlib, args.device,
                                     deadline=result_deadline, until=result_deadline, outcome="status")
        if not remaining() > 0:
            log.info("[vision-root] budget expired")
            return
        if verdict is not None:
            if verdict == "unsat":
                _publish(args.output, "unsat", deadline=result_deadline)
                if not remaining() > 0:
                    _publish(args.output, "unknown")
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

    def write_sat(x: torch.Tensor, source: str | None = None) -> bool:
        if source:
            evidence.attempt(source, "candidate", "proposed")
        valid = replay_sat(x)
        if valid:
            evidence.attempt("original_onnx", "witness", "valid")
        elif remaining() <= 0:
            evidence.attempt("original_onnx", "witness", "timeout", "deadline")
        else:
            evidence.attempt("original_onnx", "witness", "rejected", "candidate_rejected")
        return valid

    def replay_sat(x: torch.Tensor) -> bool:
        from vnncomp.case_witness import prepare_case_witness
        from vnncomp.onnx_replay import exact_assignment, inside_box, original_forward
        from vnncomp.witness_check import check_witness, original_property

        # Validation failures leave no publishable assignment. Keep the original
        # ONNX result in the assignment even for lifted verification models.
        draft = Path(f"{args.output}.witness")
        _publish(args.output, "unknown")
        try:
            if io_decls is None:
                from vnncomp.dense_witness import write_dense_witness
                write_dense_witness(draft, args.onnx, args.vnnlib, x, input_dim, raw_forward)
                log.info("[witness] valid=True dense multi-input")
                log.info("[onnx-replay] valid=True dense multi-input")
                if remaining() <= 0:
                    return False
                os.replace(draft, args.output)
                return True
            spec = Path(args.vnnlib)
            x, forward = prepare_case_witness(args.onnx, io_decls, x, input_dim, raw_forward)
            prop = original_property(spec.read_text(), *io_decls)
            x = inside_box(x, spec, io_decls, prop=prop)
            if len(prop.lb) == 2 and io_decls[1][1] == "real":
                from vnncomp.scalar_root import check_scalar_witness
                if not check_scalar_witness(args.onnx, prop, x):
                    return False
            onnx_forward = original_forward(args.onnx, io_decls) if forward is raw_forward else forward
            exact_assignment(draft, io_decls, x, onnx_forward(x))
            valid, details = check_witness(draft, spec, *io_decls, forward, prop=prop)
            log.info(f"[witness] valid={valid} {details}")
            if not valid:
                return False
            valid, details = check_witness(draft, spec, *io_decls, onnx_forward,
                                           prop=prop, require_output_match=True)
            log.info(f"[onnx-replay] valid={valid} {details}")
            if valid and remaining() > 0:
                os.replace(draft, args.output)
                return True
            return False
        except Exception as exc:
            log.info(f"[witness] valid=False {type(exc).__name__}: {exc}")
            return False
        finally:
            draft.unlink(missing_ok=True)

    if root_candidate is not None and remaining() > 0 and write_sat(root_candidate):
        return

    if getattr(args, "activation_vertices", False) and n_models == 1 and remaining() > 1.:
        from act.back_end.solver.activation_vertices import activation_vertices
        try:
            until = time.monotonic() + min(5., remaining() * .25)
            for candidate in activation_vertices(raw_model, wrapped_models[0], until):
                if remaining() > 0 and write_sat(candidate, "activation_vertices"):
                    return
        except (AttributeError, IndexError, TypeError, RuntimeError, ArithmeticError, ValueError) as exc:
            log.info("[activation-vertices] proposal unavailable (%s)", exc)

    secant_seed = getattr(args, "joint_secant", False)
    if (getattr(args, "joint_lp", False) or secant_seed) and n_models == 1 and remaining() > 1.:
        from act.back_end.solver.joint_lp import joint_candidates
        try:
            until = time.monotonic() + min(20., remaining() * .5)
            for candidate in joint_candidates(raw_model, wrapped_models[0], until, secant_seed=secant_seed):
                if remaining() > 0 and write_sat(candidate, "joint_secant" if secant_seed else "joint_lp"):
                    return
        except (ImportError, TypeError, RuntimeError, ArithmeticError, ValueError) as exc:
            log.info("[joint-lp] candidate recovery unavailable (%s)", exc)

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
                    if matches(value) and write_sat(x, "quantized_box"):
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
            if ce is not None and write_sat(ce.input if hasattr(ce, "input") else ce, args.attack):
                return

    if remaining() <= 1.0:
        _publish(args.output, "timeout")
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
            results = tuple(verify_once(net, model_fn=lambda x: concrete_forward(net, x)))
            expected = lane_box(wrapped)[0].shape[0]
            if len(results) != expected:
                raise RuntimeError(f"incomplete bound propagation over {expected} lanes")
            for result in results:
                evidence.bound_result(result, stage="verify_once")
            counts = {status.name: sum(r.status == status for r in results) for status in VerifyStatus}
            log.info("[multi-lane] rows=%d outcomes=%s", expected, counts)
            return results

        def budget_left():
            return min(remaining(), deadline - time.monotonic())

        def _verify(tier, budget):
            if tier != "dual" and getattr(args, "quantized_affine", False):
                from act.back_end.dual_tf.tf_smooth import quantize_affine
                with quantize_affine():
                    return _verify_tier(tier, budget)
            return _verify_tier(tier, budget)

        def _verify_tier(tier, budget):
            cfg, dual_cfg = _solver_config(args, tier)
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
                quick = replace(cfg, intermediate_refine_iters=0, phase_lp=False, pattern_pivot=False,
                                recover_witness=False, root_screen_only=True, column_cuts=False, climb_lift_rows=False,
                                shifted_cuts=False, expand_cuts=False, reuse_dual=False, replay_prices=False,
                                bias_columns=False, full_columns=False, lane_columns=False,
                                substitution_candidates=128, max_nodes=min(cfg.max_nodes, 512),
                                presolve_time_fraction=0.)
                began = time.monotonic()
                evidence.begin_bab(quick, dual_cfg, "root_screen")
                res = verify_bab_batched(net, solver_factory=TorchLPSolver, config=quick,
                                         max_batch_size=args.max_batch_size,
                                         time_budget_s=max(0., min(budget_left(), budget, 15.)),
                                         dual_config=dual_cfg)
                evidence.bound_result(res, stage="root_screen")
                screen_stats = dict(quick_nodes=res.metadata.get("nodes", 0),
                                    quick_s=round(time.monotonic() - began, 4))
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
                                         dual_config=dual_cfg)
                evidence.bound_result(res)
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

        if args.solver_tier != "auto":
            return _verify(args.solver_tier, budget_left())
        # Input splits recompute bounds per sub-box, so give the one-shot
        # tier the full budget there. Larger networks get a short first pass.
        first = _verify("dual", budget_left() if low_dim else min(budget_left(), 15.0))
        if (first.status in (VerifyStatus.CERTIFIED, VerifyStatus.FALSIFIED)
                or first.metadata.get("tier_independent_replay") or budget_left() <= 1.0):
            return first
        return _verify("dual_alpha_eta", budget_left())

    aggregate = DisjunctResults(n_models)
    deadline = time.monotonic() + remaining()
    for index, budget in aggregate.pending(deadline):
        assert budget is not None
        if remaining() <= 1.0:
            evidence.attempt("aggregation", "disjunct", "timeout", "deadline")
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
        "scalar-root": "exclude polynomial clauses using an exact scalar output range",
        "linear-root": "bound both signed controller errors over an input partition",
        "power-root": "verify line limits or nodal power balance using interval enclosures",
        "lyapunov-root": "use checked phase and quadratic bounds for supported Lyapunov queries",
        "binary-root": "use exact binary propagation for recognized two-layer ReLU constraints",
        "hinge-root": "bound a binary one-hidden-layer ReLU margin by a concave minorant",
        "dense-cover": "bound dense classifiers on a complete cover of first-layer ReLU phases",
        "generator-cover": "enclose a scalar attention generator on a complete input partition",
        "coordinate-root": "bound a dense output or a conjunction of pairwise comparisons",
        "paired-root": "prove shared-input equivalence with paired affine propagation",
        "lattice-root": "propagate exact rational comparisons through recognized min/max networks",
        "affine-boxes": "verify scalar CNN properties by affine propagation on closed input boxes",
        "normalized-root": "use checked affine propagation for supported normalized outputs",
        "plain-root": "reuse root bounds without split refresh",
        "fast-root": "try fixed-slope intermediate bounds before full refinement",
        "quantized-affine": "propagate affine supports through quantizers on the iterative dual tier",
        "vision-root": "use certificate-gated root checks on pinned ViTs and sparse VGG16 boxes",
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
            except BaseException as exc:
                evidence.attempt("runner", "execution", "failed", type(exc).__name__)
                traceback.print_exc(file=sys.stderr)
                _publish(args.output, "unknown")
                return 1
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        _publish(args.output, "unknown")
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

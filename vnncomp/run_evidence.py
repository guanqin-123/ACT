"""Optional per-run evidence, separate from the VNN-COMP result file.

Only observed calls contribute to attribution. An enabled option is not
evidence that the corresponding verifier proved anything. Write each event
immediately so a process deadline can leave a useful, explicitly partial log.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields
import json
import os
from pathlib import Path
import time

from vnncomp.root_dispatch import RootResult, State, interpret

_CURRENT = ContextVar("act_run_evidence", default=None)
_MISSING = "unattributed"


class _Run:
    def __init__(self, stream, run_id, args):
        self.stream = stream
        self.run_id = run_id
        self.args = args
        self.methods = {}
        self.proofs = {}
        self.candidate = None
        self.witness_replay = None
        self.certificate_replays = {}
        self.reason = None
        self.entered_bab = False
        self.relation_count = 0
        self.last_config = None
        self.recognition = {}

    def emit(self, event, **payload):
        if self.stream is None:
            return
        try:
            record = dict(run_id=self.run_id, event=event, **payload)
            self.stream.write(json.dumps(record, allow_nan=False, default=str) + "\n")
            self.stream.flush()
        except (OSError, ValueError, TypeError):
            # A partial stream cannot be used as a final attribution.
            self.stream = None

    def finish(self):
        try:
            with Path(self.args.output).open("rb") as stream:
                verdict = stream.readline(32).strip().decode("ascii")
        except (OSError, UnicodeError):
            verdict = "unknown"
        if verdict not in ("sat", "unsat", "unknown", "timeout"):
            verdict = "unknown"
        certificate = None
        reason = self.reason
        if verdict == "sat":
            # The two-network adapter transfers the candidate by exception
            # and replaces the answer only after its own independent audit.
            if self.candidate and str(self.args.onnx).startswith("["):
                self.witness_replay = "paired_onnx_valid"
            reason = "witness_published"
        elif verdict == "unsat":
            certificate = "+".join(self.proofs) or _MISSING
            reason = "proof_published"
        elif verdict == "timeout":
            reason = "deadline"
        # A witness may fail before an unrelated proof succeeds. Attribute
        # replay only to the methods participating in the published proof.
        methods = self.proofs if verdict == "unsat" else self.certificate_replays
        statuses = {m: self.certificate_replays.get(m, "not_observed") for m in methods}
        observed = set(statuses.values())
        proof_replay = ("not_observed" if not observed else
                        next(iter(observed)) if len(observed) == 1 else "mixed")
        witness_replay = self.witness_replay or "not_observed"
        # Retain the original single field for older receipt readers.
        legacy = proof_replay if verdict != "sat" and proof_replay != "not_observed" else witness_replay
        self.emit("final", verdict=verdict, candidate_source=self.candidate or _MISSING,
                  certificate_source=certificate or _MISSING, replay_status=legacy,
                  witness_replay_status=witness_replay, certificate_replay_status=proof_replay,
                  certificate_replays=statuses,
                  reason=reason or _MISSING, entered_bab=self.entered_bab,
                  relation_count=self.relation_count, methods=list(self.methods))


@contextmanager
def capture(args):
    """Run only when a receipt owner supplies both the ID and a fresh sidecar."""
    path, run_id = os.getenv("ACT_EVIDENCE_FILE"), os.getenv("ACT_RUN_ID")
    if not path or not run_id:
        yield
        return
    try:
        stream = open(path, "x", encoding="utf8")
    except OSError:
        yield
        return
    run = _Run(stream, run_id, args)
    token = _CURRENT.set(run)
    try:
        options = {k: v for k, v in vars(args).items()
                   if k not in ("onnx", "vnnlib", "output") and not k.startswith("llm_")}
        run.emit("config", stage="entry", device=args.device, dtype=args.dtype, config=options, dual={})
        yield
    finally:
        _CURRENT.reset(token)
        run.finish()
        try:
            stream.close()
        except OSError:
            pass


def attempt(method: str, stage: str, status: str, reason: str = "") -> None:
    run = _CURRENT.get()
    if run is None:
        return
    run.methods[method] = None
    if stage == "recognition" or (stage == "adapter" and status == "failed"):
        run.recognition[method] = status
    if stage == "candidate" and status == "proposed":
        run.candidate, run.witness_replay = method, None
    elif stage == "witness":
        run.witness_replay = status
    elif stage == "replay":
        run.certificate_replays[method] = "incomplete" if status == "started" else status
    elif stage == "certificate" and status == "proved":
        run.proofs[method] = None
    if status in ("timeout", "failed", "rejected", "inconclusive", "unrecognized"):
        run.reason = reason or status
    run.emit("attempt", method=method, stage=stage, status=status, reason=reason)


def _invoke(fn, *args, outcome, until, **kwargs):
    """Use the same contract for the verifier and the optional evidence log."""
    name = getattr(fn, "__name__", _MISSING)
    run = _CURRENT.get()
    if run is not None:
        run.recognition.pop(name, None)
        run.certificate_replays.pop(name, None)
    attempt(name, "root", "started")
    try:
        value = fn(*args, **kwargs)
        result = interpret(value, outcome)
    except Exception as exc:
        if run is None or run.candidate != name:
            attempt(name, "adapter", "failed", type(exc).__name__)
        raise
    if not time.monotonic() < until:
        attempt(name, "root", "timeout", "deadline")
        result = RootResult(State.EXPIRED)
    elif result.state is State.PROVED:
        attempt(name, "certificate", "proved")
    elif result.state is State.CANDIDATE:
        attempt(name, "candidate", "proposed")
    elif run is not None:
        if name not in run.recognition:
            attempt(name, "recognition", "unrecognized", "no matching graph or property")
        elif run.recognition[name] == "recognized":
            attempt(name, "root", "inconclusive", "recognized_without_proof")
    return value, result


def observe_root(fn, *args, outcome="proof", until, **kwargs) -> RootResult:
    return _invoke(fn, *args, outcome=outcome, until=until, **kwargs)[1]


def root_call(fn, *args, outcome="proof", until, **kwargs):
    """Keep the adapter's original return type for callers outside the runner."""
    return _invoke(fn, *args, outcome=outcome, until=until, **kwargs)[0]


def _settings(config):
    return {f.name: getattr(config, f.name) for f in fields(config)
            if f.name not in ("llm_probe_api_key_env", "llm_probe_base_url")}


def begin_bab(config, dual, stage):
    run = _CURRENT.get()
    if run is None:
        return
    run.entered_bab = True
    state = dict(stage=stage, device=run.args.device, dtype=run.args.dtype,
                 config=_settings(config), dual=_settings(dual))
    if run.last_config != state:
        run.emit("config", **state)
        run.last_config = state


def bound_result(result, *, stage="bab"):
    """Count every actual call, even if its log is too long for the text summary."""
    run = _CURRENT.get()
    if run is None:
        return
    status = result.status.name
    meta = result.metadata or {}
    source = meta.get("resolved_by")
    method = stage if not source else f"{stage}.{source}"
    run.methods[method] = None
    if stage != "verify_once":
        relations = meta.get("climb_relation_pairs")
        if relations is None and run.last_config and run.last_config["config"].get("climb_relations") == "off":
            relations = 0
        if run.relation_count is not None:
            run.relation_count = None if relations is None else run.relation_count + relations
        run.emit("bab", status=status, method=method, climb_relation_pairs=relations,
                 nodes=meta.get("nodes"), peak_cuda_allocated_bytes=meta.get("peak_cuda_allocated_bytes"),
                 reason=meta.get("reason", ""), relation_cores=meta.get("climb_relation_cores"))
    if status == "FALSIFIED":
        attempt(method, "candidate", "proposed")
    elif status == "CERTIFIED":
        attempt(method, "certificate", "proved")
    else:
        attempt(method, "bound", "timeout" if status == "TIMEOUT" else "inconclusive",
                meta.get("reason") or status.lower())

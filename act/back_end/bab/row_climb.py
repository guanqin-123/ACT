"""CLIMB restricted to an output query or the descendants of a single lane."""
from __future__ import annotations

from dataclasses import replace

import torch

from act.back_end.bab.climb import ClimbSession, propagate
from act.back_end.bab.node import SubproblemBatch, _state_spec_row_count
from act.back_end.layer_schema import LayerKind
from act.back_end.solver.solver_base import SolveStatus


class RowClimb:
    """Separate certificate libraries for different output rows in a mixed wave.

    Learn from root-box proofs only. A replay with fewer literals must use
    split-free reference intervals, never intervals projected on the source
    lane. No library escapes verify_bab_batched.
    """

    def __init__(self, config, net, kind, dual):
        # The outer search owns root screening and substitution. A local
        # CLIMB session only replays certificates for its assigned row.
        self.config = replace(config, spec_row_lanes=False, climb_enabled=True,
                              screen_rows=False, substitute=False, column_cuts=False,
                              climb_lift_rows=False, shifted_cuts=False, expand_cuts=False,
                              reuse_dual=False, replay_prices=False, bias_columns=False,
                              full_columns=False, lane_columns=False,
                              climb_by_row=False, climb_probes=False, phase_cuts=False,
                              multi_bounds=False, multi_dual=False, child_policy="full",
                              climb_core_source="replay", climb_merge_enabled=False,
                              climb_complement_bounding=False, climb_max_cores=min(128, config.climb_max_cores))
        self.net, self.kind, self.dual = net, kind, dual
        self.sessions: dict[int, ClimbSession] = {}
        self.discharged = 0
        self.imported = 0
        self.partitions = {}
        self.forced = 0
        self.early_discharged = 0

    def import_residual(self, banks, unresolved):
        """Only a single remaining objective may use the common -1 key."""
        rows = unresolved.tolist()
        from act.back_end.bab.climb import CoreProof, CoreSource
        for row in rows:
            evidence = banks.get(row)
            if evidence is None or (evidence.bank is None and getattr(evidence,"partition",None) is None):
                continue
            key = row if len(rows)>1 else -1
            if key not in self.sessions:
                self.sessions[key] = ClimbSession.from_config(
                    self.config, self.net, self.kind, self.dual)
            if getattr(evidence,"partition",None) is not None:
                self.partitions[key] = evidence.partition
            if evidence.bank is None:
                continue
            proof = CoreProof(evidence.bank, CoreSource.DUAL, suppress_complements=True)
            self.imported += self.sessions[key].learn_cores(proof)

    def before_push(self, children, parent_index):
        """Skip the solve entirely on children discharged by learned clauses."""
        if not self.sessions or not children.split_signs:
            return children, parent_index
        reduced, kept = self.restrict(children)
        self.early_discharged += children.batch_size-len(kept)
        return reduced, parent_index.index_select(0, kept.to(parent_index.device))

    @staticmethod
    def keys(batch):
        # No spec_rows means one fixed set of objectives for the entire solve.
        if batch.spec_rows is None:
            return [-1] * batch.batch_size
        if batch.spec_rows.shape != (batch.batch_size, 1):
            raise ValueError("row-local CLIMB requires exactly one objective per split lane")
        return batch.spec_rows[:, 0].tolist()

    def learn(self, batch, result):
        statuses = result.solution.statuses
        if SolveStatus.UNSAT not in statuses or not batch.split_signs:
            return
        keys = self.keys(batch)
        # All replay references are unconditional. Split refresh, if selected,
        # will reconstruct any conditional bounds from these and the literals.
        if result.base_reference_bounds is None:
            return
        source = replace(result, reference_bounds=result.base_reference_bounds)
        for key in sorted({k for k, s in zip(keys, statuses) if s == SolveStatus.UNSAT}):
            if key not in self.sessions:
                self.sessions[key] = ClimbSession.from_config(
                    self.config, self.net, self.kind, self.dual)
            masked = tuple(s if k == key else SolveStatus.UNKNOWN for k, s in zip(keys, statuses))
            self.sessions[key].learn(batch, masked, source, batch.batch_size, allow_complements=False)

    def _project(self, part, query, codec):
        # Only geometry and signs are needed to propagate partial proofs.
        from act.back_end.bab.climb import apply_literal_assignments
        if _state_spec_row_count(part) != 1:
            return part, torch.arange(part.batch_size, device=part.lb.device)
        active = torch.zeros((part.batch_size,len(query.columns)),device=part.lb.device,dtype=torch.int8)
        layers,neurons,_ = codec.decode_tensor(query.columns)
        for lid, signs in (part.split_signs or {}).items():
            slots = torch.where(layers == lid)[0]
            active[:,slots] = signs[:,0,neurons[slots]].sign().to(torch.int8)
        live, forced = query.consequences(active)
        keep = torch.where(live)[0]
        extra = forced.masked_fill(active != 0, 0)
        self.forced += int(extra.count_nonzero())
        if not len(keep):
            return part.select(keep), keep
        return apply_literal_assignments(part.select(keep), extra[keep], query.columns-1, codec),keep

    def restrict(self, batch):
        device = batch.lb.device
        if not self.partitions and not any(s.library.core_count for s in self.sessions.values()):
            return batch, torch.arange(batch.batch_size, device=device)
        groups = {}
        for i, key in enumerate(self.keys(batch)):
            groups.setdefault(key, []).append(i)
        if not any(key in self.partitions or (key in self.sessions and self.sessions[key].library.core_count) for key in groups):
            return batch, torch.arange(batch.batch_size, device=device)

        # propagate only needs geometry and signs. It snapshots decisions and
        # selects survivors internally. Leave the real decisions, provenance
        # and large optimizer tensors in place until we know the final gather.
        geometry = SubproblemBatch(batch.lb, batch.ub, batch.depths, split_signs=batch.split_signs)
        updates, indices = [], []
        offset = 0
        for key, rows in groups.items():
            session = self.sessions.get(key)
            idx = torch.tensor(rows, device=device)
            if session and (session.library.core_count or key in self.partitions):
                part = geometry.select(idx)
                if session.library.core_count:
                    (part,), (keep,) = propagate((part,), session.library, session.codec,
                                                 core_chunk=self.config.climb_propagate_core_chunk)
                    idx = idx.index_select(0, keep)
                if len(idx) and key in self.partitions:
                    part, keep = self._project(part, self.partitions[key], session.codec)
                    idx = idx.index_select(0, keep)
                if len(idx) and part.split_signs:
                    updates.append((slice(offset, offset + len(idx)), part.split_signs))
                self.discharged += len(rows) - len(idx)
            indices.append(idx)
            offset += len(idx)
        keep = torch.cat(indices)
        out = batch.select(keep)
        for span, signs in updates:
            if out.split_signs is None:
                out.split_signs = {}
            for lid, values in signs.items():
                if lid not in out.split_signs:
                    out.split_signs[lid] = values.new_zeros((len(keep), *values.shape[1:]))
                out.split_signs[lid][span] = values
        return out, keep

    def metadata(self):
        return dict(row_climb_libraries=len(self.sessions), row_climb_discharged=self.discharged,
                    row_climb_imported=self.imported, row_climb_saved_bounds=self.early_discharged,
                    row_climb_forced=self.forced, row_climb_partitions=len(self.partitions),
                    row_climb_cores=sum(s.library.core_count for s in self.sessions.values()),
                    row_climb_deleted_literals=sum(s.metrics.cost_deleted_literals for s in self.sessions.values()))


def restrict_children(net, children: SubproblemBatch, parents: torch.Tensor, proofs, counts):
    """If P and sign s prove safety, all remaining violations in P require -s.

    The proof may depend on the complete lane, objective and input box. Apply
    only to children of that exact lane, including non-winning candidates.
    """
    layers, neurons, proven = proofs
    rows, slots, directions = torch.where(proven.index_select(0, parents))
    if not rows.numel():
        return children, parents
    lanes = parents.index_select(0, rows)
    lids, cols = layers[lanes, slots], neurons[lanes, slots]
    signs = dict(children.split_signs or {})
    drop = torch.zeros_like(parents)
    added = drop.new_zeros(())
    for lid in lids.unique().tolist():
        layer = net.by_id[lid]
        if layer.kind != LayerKind.RELU:
            continue
        select = lids == lid
        # Shortlists can name a neuron twice. Reduce on (child, neuron)
        # before writing so opposing proofs discharge the entire child.
        # Temporary tables scale with the proof count, not the layer width.
        width = len(layer.out_vars)
        cells, inverse = torch.unique(rows[select] * width + cols[select], return_inverse=True)
        direction = directions[select]
        plus = torch.ones_like(cells).scatter_reduce_(0, inverse, direction, "amin") == 0
        minus = torch.zeros_like(cells).scatter_reduce_(0, inverse, direction, "amax") == 1
        child, col = cells // width, cells % width
        current = signs.get(lid)
        if current is None:
            current = children.lb.new_zeros((len(parents), _state_spec_row_count(children), width))
        else:
            current = current.clone()
        old = current[child, :, col]
        conflict = (plus & minus) | (plus & (old > 0).all(1)) | (minus & (old < 0).all(1))
        drop.scatter_reduce_(0, child, conflict.long(), "amax")
        inferred = (minus.to(old) - plus.to(old)) * (old == 0).all(1)
        added += inferred.count_nonzero()
        current[child, :, col] = old + inferred[:, None]
        signs[lid] = current
    counts["probe_proofs"] += int(proven.count_nonzero())
    counts["probe_forced"] += int(added)
    keep = torch.where(drop == 0)[0]
    counts["probe_pruned"] += len(parents) - len(keep)
    if not len(keep):
        return None, parents[:0]
    out = replace(children, split_signs=signs)
    if len(keep) == len(parents):
        return out, parents
    return out.select(keep), parents.index_select(0, keep)

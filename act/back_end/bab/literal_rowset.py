# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""Exact sets of canonical signed-literal rows kept as tensors."""

from __future__ import annotations

import torch

# Odd 64-bit multipliers (splitmix64), written as signed int64 values.
_MIX_A = -7046029254386353131
_MIX_B = -4658895280553007687


def _row_hash(rows: torch.Tensor) -> torch.Tensor:
    """Order-independent hash of each row's literals; zero padding adds nothing."""
    mixed = rows * _MIX_A
    mixed = (mixed ^ (mixed >> 31)) * _MIX_B
    return mixed.masked_fill(rows == 0, 0).sum(1)


def _pad(rows: torch.Tensor, width: int) -> torch.Tensor:
    return torch.nn.functional.pad(rows, (0, width - rows.shape[1]))


class LiteralRowSet:
    """A set of canonical literal rows (sorted by variable, zero padded).

    Hashes only propose members; exact row comparison decides. Removed rows
    stay as dead entries until they outnumber the live ones.
    """

    def __init__(self) -> None:
        self._rows: torch.Tensor | None = None
        self._hash: torch.Tensor | None = None
        self._live: torch.Tensor | None = None
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def _match(self, rows: torch.Tensor) -> torch.Tensor:
        """Index of each row's live entry, or -1."""
        found = torch.full((rows.shape[0],), -1, dtype=torch.long, device=rows.device)
        if not self._count or not rows.shape[0]:
            return found
        assert self._rows is not None and self._hash is not None and self._live is not None
        query = rows.to(self._rows.device)
        live = torch.where(self._live)[0]
        hashes, order = self._hash[live].sort()
        wanted = _row_hash(query)
        lo = torch.searchsorted(hashes, wanted)
        counts = torch.searchsorted(hashes, wanted, right=True) - lo
        pairs = int(counts.sum())
        if not pairs:
            return found
        which = torch.repeat_interleave(torch.arange(query.shape[0], device=query.device), counts)
        offsets = torch.arange(pairs, device=query.device) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        entries = live[order[lo[which] + offsets]]
        width = max(query.shape[1], self._rows.shape[1])
        equal = (_pad(query, width)[which] == _pad(self._rows, width)[entries]).all(1)
        found[which[equal].to(found.device)] = entries[equal].to(found.device)
        return found

    def contains(self, rows: torch.Tensor) -> torch.Tensor:
        return self._match(rows) >= 0

    def add(self, rows: torch.Tensor) -> torch.Tensor:
        """Insert rows; return the distinct rows that were absent."""
        rows = torch.unique(rows, dim=0) if rows.shape[0] > 1 else rows
        new = rows[self._match(rows) < 0]
        if not new.shape[0]:
            return new
        if self._rows is None:
            self._rows, self._hash = new, _row_hash(new)
            self._live = torch.ones(new.shape[0], dtype=torch.bool, device=new.device)
        else:
            assert self._hash is not None and self._live is not None
            if self._live.numel() > 2 * self._count:
                self._rows, self._hash = self._rows[self._live], self._hash[self._live]
                self._live = self._live[self._live]
            new = new.to(self._rows.device)
            width = max(new.shape[1], self._rows.shape[1])
            self._rows = torch.cat((_pad(self._rows, width), _pad(new, width)))
            self._hash = torch.cat((self._hash, _row_hash(new)))
            self._live = torch.cat((self._live, self._live.new_ones(new.shape[0])))
        self._count += new.shape[0]
        return new

    def discard(self, rows: torch.Tensor) -> torch.Tensor:
        """Remove rows; return the distinct rows that were present."""
        hit = torch.unique(self._match(rows))
        hit = hit[hit >= 0]
        if not hit.numel():
            return rows[:0]
        assert self._rows is not None and self._live is not None
        hit = hit.to(self._live.device)
        self._live[hit] = False
        self._count -= hit.numel()
        return self._rows[hit]

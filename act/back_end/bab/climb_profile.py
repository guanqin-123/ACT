# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""CLIMB frontier storage and CUDA synchronization measurements."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields
import warnings

import torch

from act.back_end.bab.node import SubproblemBatch, tensor_storage_bytes
from act.back_end.solver.solver_dual import _alpha_tree_leaves


class FrontierCopies:
    """Accumulate destination payload bytes and peak resident bytes per row."""

    def __init__(self) -> None:
        self.copied = 0
        self.peak_by_field: dict[str, float] = {}
        self.wave_by_field: dict[str, float] = {}

    def copy(self, batch: SubproblemBatch) -> None:
        self.copied += tensor_storage_bytes(batch.tensors())

    def observe(self, batch: SubproblemBatch) -> None:
        for field in fields(batch):
            size = tensor_storage_bytes(_alpha_tree_leaves(getattr(batch, field.name)))
            per_row = size / batch.batch_size
            for peak in (self.peak_by_field, self.wave_by_field):
                peak[field.name] = max(peak.get(field.name, 0), per_row)


class CudaWaveSyncs:
    """Count warnings for the synchronizations covered by CUDA debug mode."""

    _message = "called a synchronizing CUDA operation"

    def __init__(self) -> None:
        self.total = 0
        self._warnings: list[warnings.WarningMessage] = []
        self._wave_done = 0
        self.trace_row: dict[str, int | float | None | dict[str, float]] | None = None

    @property
    def wave(self) -> int:
        return self._wave_done + self._active_count()

    def _active_count(self) -> int:
        return sum(
            self._message in str(warning.message) for warning in self._warnings
        )

    @property
    def total_current(self) -> int:
        return self.total + self._active_count()

    @contextmanager
    def count(self) -> Iterator[None]:
        self._wave_done = 0
        self.trace_row = None
        previous = torch.cuda.get_sync_debug_mode()
        if previous == 2:  # Preserve the caller's strict synchronization policy.
            yield
            return
        try:
            with warnings.catch_warnings(record=True) as captured:
                self._warnings = captured
                warnings.filterwarnings("always", message=self._message)
                torch.cuda.set_sync_debug_mode("warn")
                yield
        finally:
            torch.cuda.set_sync_debug_mode(previous)
            self._wave_done = self.wave
            self.total += self._wave_done
            if self.trace_row is not None:
                self.trace_row["climb_host_syncs"] = self._wave_done
                self.trace_row = None
            for warning in self._warnings:
                if self._message not in str(warning.message):
                    warnings.warn_explicit(warning.message, warning.category,
                                           warning.filename, warning.lineno)
            self._warnings = []

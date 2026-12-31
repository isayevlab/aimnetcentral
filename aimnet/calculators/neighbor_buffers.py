"""Reusable neighbor buffers for fixed-layout input adapters: nvalchemi matrices, and lists of blocks of atoms.

This module owns topology storage, not model arithmetic. Both eager callers
and CUDA-graph adapters may use it. Buffer capacities and the layout are fixed;
coordinate-dependent neighbors are rebuilt for every call.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from nvalchemiops.torch.neighbors import batch_naive_neighbor_list
from torch import Tensor, nn

if TYPE_CHECKING:
    from aimnet.kernels.atom_blocks_wp import AtomBlocks  # type: ignore[attr-defined]


class ReusableNeighborMatrix:
    """A nonperiodic, batched neighbor matrix using nvalchemi's public API.

    ``batch_idx`` and ``batch_ptr`` must describe a validated contiguous layout.
    Result tensors are borrowed and overwritten by :meth:`fill`. Counts may
    exceed ``capacity``; callers must check that condition before consuming a
    result externally and rebuild with larger buffers if necessary. Captured
    callers perform that check after replay, outside the captured region.
    """

    def __init__(
        self,
        cutoff: float,
        batch_idx: Tensor,
        batch_ptr: Tensor,
        capacity: int,
        fill_value: int,
    ):
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if batch_idx.ndim != 1 or batch_ptr.ndim != 1 or batch_ptr.numel() < 2:
            raise ValueError("batch_idx and batch_ptr must describe a flat batched layout")
        if batch_idx.device != batch_ptr.device:
            raise ValueError("batch metadata must share a device")
        self.cutoff = float(cutoff)
        self.capacity = capacity
        self.fill_value = int(fill_value)
        # Own immutable copies: a caller reusing/mutating its buffers must not
        # silently change the ownership of a captured neighbor operation.
        self.batch_idx = batch_idx.to(torch.int32).clone()
        self.batch_ptr = batch_ptr.to(torch.int32).clone()
        self.matrix = torch.empty((batch_idx.numel(), capacity), dtype=torch.int32, device=batch_idx.device)
        self.counts = torch.empty((batch_idx.numel(),), dtype=torch.int32, device=batch_idx.device)

    def fill(self, coord: Tensor) -> tuple[Tensor, Tensor]:
        """Rebuild into the owned buffers on PyTorch's current stream.

        nvalchemi >= 0.5 performs buffer reset and Torch/Warp stream ordering
        internally. No private launcher, extra stream context, host scalar
        read or neighbor-width trimming is needed here.
        """
        if coord.ndim != 2 or coord.shape != (self.batch_idx.numel(), 3):
            raise ValueError("coordinates must match the fixed (total_atoms, 3) layout")
        if coord.device != self.matrix.device:
            raise ValueError("coordinates must be on the neighbor-buffer device")
        if coord.dtype not in (torch.float32, torch.float64):
            raise TypeError("neighbor coordinates must be float32 or float64")
        return batch_naive_neighbor_list(
            positions=coord,
            cutoff=self.cutoff,
            batch_idx=self.batch_idx,
            batch_ptr=self.batch_ptr,
            max_neighbors=self.capacity,
            half_fill=False,
            fill_value=self.fill_value,
            neighbor_matrix=self.matrix,
            num_neighbors=self.counts,
            # Fixed kernel choice. Rows are filled with atomic adds, so the neighbor order (and the floating-point
            # summation order downstream) is not guaranteed to match the regular path's lists.
            strategy="scalar",
        )


class ReusableAtomBlocks:
    """Buffers for blocks of four atoms with one neighbor list each (``aimnet.kernels.atom_blocks_wp``).

    ``sizes``: atoms of every structure, which occupy consecutive rows; the remaining rows, up to ``rows``, are dummy
    atoms. With ``padded=True`` atoms inside the structures may have ``numbers == 0``, and different ones in every call.
    As for :class:`ReusableNeighborMatrix`, results are overwritten by :meth:`fill` and counts may exceed ``capacity``.
    """

    # Atoms of larger structures are ordered along a space-filling curve in every call, so that blocks stay compact.
    ORDERED_ABOVE = 64

    def __init__(
        self, cutoff: float, sizes: Sequence[int], rows: int, capacity: int, device: torch.device, padded: bool = False
    ):
        from aimnet.kernels.atom_blocks_wp import BLOCK, AtomBlocks  # type: ignore[attr-defined]

        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        if capacity < 1 or min(sizes) < 1 or sum(sizes) > rows:
            raise ValueError("capacity and structure sizes must be positive, and the structures must fit into the rows")
        with torch.device("cpu"):  # whatever PyTorch's default device is
            size = torch.tensor(list(sizes))
            end = size.cumsum(0)
            blocks = (size + BLOCK - 1) // BLOCK
            structures = torch.stack((end - size, end, blocks.cumsum(0) - blocks), 1).int()
            n_blocks, real_rows = int(blocks.sum()), int(end[-1])
            structure_of_row = torch.arange(len(size)).repeat_interleave(size).int()
            structure_of_row = nn.functional.pad(structure_of_row, (0, rows - real_rows), value=len(size) - 1)
            atoms = torch.full((n_blocks * BLOCK,), -1, dtype=torch.int32)
            place = torch.arange(real_rows) + (structures[:, 2] * BLOCK - structures[:, 0]).repeat_interleave(size)
            atoms[place] = torch.arange(real_rows, dtype=torch.int32)
        self.cutoff, self.capacity = float(cutoff), int(capacity)
        self.counts = torch.empty((n_blocks,), dtype=torch.int32, device=device)
        self.blocks = AtomBlocks(
            atoms=atoms.to(device),
            block_rows=structures[:, :2].repeat_interleave(blocks, 0).contiguous().to(device),
            entries=torch.empty((n_blocks * self.capacity,), dtype=torch.int32, device=device),
            counts=self.counts,
            capacity=self.capacity,
            structures=structures.to(device),
            structure_of_row=structure_of_row.to(device),
            real_rows=real_rows,
            padded=padded,
        )
        ordered = int(size.max()) > self.ORDERED_ABOVE
        self._keys = torch.empty((rows,), dtype=torch.int32, device=device) if ordered else None

    @staticmethod
    def capacity_for(longest: int, largest: int) -> int:
        """Capacity for lists of which the ``longest`` was counted now, for structures of up to ``largest`` atoms.

        Lists depend on the orientation of a structure, not only on its density, so they get twice the room. A list has
        at most one entry per atom."""
        return min(max(16, 2 * longest), largest)

    @torch.no_grad()
    def fill(self, coord: Tensor, numbers: Tensor) -> AtomBlocks:
        """Rebuild for ``coord`` (rows, 3), float32, and ``numbers`` (rows,), int64, on PyTorch's current stream."""
        from aimnet.kernels.atom_blocks_wp import fill_atom_blocks  # type: ignore[attr-defined]

        rows = self.blocks.structure_of_row.shape[0]
        if (
            coord.shape != (rows, 3)
            or numbers.shape != (rows,)
            or {coord.device, numbers.device} != {self.counts.device}
        ):
            raise ValueError("coordinates and numbers must match the fixed layout and device")
        if coord.dtype != torch.float32 or numbers.dtype != torch.int64:  # the kernels read them unchecked
            raise TypeError("coordinates must be float32 and numbers int64")
        blocks = self.blocks._replace(numbers=numbers.contiguous())
        fill_atom_blocks(blocks, coord, self.cutoff, self._keys)
        return blocks

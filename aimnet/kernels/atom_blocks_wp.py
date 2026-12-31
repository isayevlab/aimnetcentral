# type: ignore  # Warp kernel annotations (wp.array(dtype=...)) are not valid static types; as in conv_sv_2d_sp_wp.py

"""Blocks of four atoms with one neighbor list each (Warp).

The atoms of a structure are cut into blocks of four that are close in space. The list of a block holds every atom that
is a neighbor of any of its atoms once, with one bit per block atom::

    entry = j | bits << 28          bit i: |R_j - R_i| < cutoff and j != i, for block atom i

The pair kernels read a neighbor once per block instead of once per pair, and evaluate distances, unit vectors and
radial functions in shared memory where they need them. No per-pair array is stored in device memory. Every kernel
gathers: a block writes the results of its own atoms only. There are no atomic additions, and repeated calls give the
same bits.

Rows are the atoms of the model's flattened tensors, in the caller's order; blocks refer to rows. A block never contains
atoms of two structures. Atoms with ``numbers == 0`` are in no block and in no list.
"""

from typing import NamedTuple

import torch
import warp as wp
from torch import Tensor

from .conv_sv_2d_sp_wp import _get_stream

BLOCK = 4  # atoms per block
STAGE = 16  # list entries evaluated together in shared memory: STAGE * BLOCK pairs, one per thread
THREADS = STAGE * BLOCK
INDEX_BITS = 28
INDEX_MASK = (1 << INDEX_BITS) - 1
RANK_THREADS = 32
CANDIDATES = 8  # atoms tested by one thread in one round of the neighbor search
CURVE_CELL = 1.5  # Angstrom, cell of the space-filling curve that orders the atoms
MANY = 0x7FFFFFFF // 4096  # stands for the number of rows, which only negative indices and Warp's debug mode read

FloatArray = wp.array(dtype=wp.float32)
FloatTable = wp.array2d(dtype=wp.float32)
FloatTable3 = wp.array3d(dtype=wp.float32)
IntArray = wp.array(dtype=wp.int32)
NumberArray = wp.array(dtype=wp.int64)
Vec3Array = wp.array(dtype=wp.vec3f)
Hits = wp.types.vector(CANDIDATES, wp.int32)
BlockPositions = wp.types.matrix((BLOCK, 3), wp.float32)


class AtomBlocks(NamedTuple):
    """Blocks and lists of one geometry. ``T`` rows, ``B`` structures of consecutive rows, ``n`` blocks."""

    atoms: Tensor  # (n * 4,) int32, row of every block atom; -1: empty place
    block_rows: Tensor  # (n, 2) int32, first and end row of the block's structure
    entries: Tensor  # (n * capacity,) int32
    counts: Tensor  # (n,) int32, counted past the capacity: check ``counts.max() <= capacity`` before using results
    capacity: int
    structures: Tensor  # (B, 3) int32, first row, end row and first block of every structure
    structure_of_row: Tensor  # (T,) int32; rows after the last structure (dummy atoms) carry the last structure
    real_rows: int  # rows that belong to structures
    padded: bool  # some of them may have ``numbers == 0``
    numbers: Tensor | None = None  # (T,) int64, atomic numbers of this geometry; 0: padding or dummy atom


# =============================================================================
# Helpers of the pair kernels
# =============================================================================


@wp.func
def table(a: FloatArray, columns: int) -> FloatTable:
    """A contiguous array as rows of ``columns`` numbers, with strides that the compiler knows, unlike an argument."""
    return wp.array(ptr=a.ptr, shape=(MANY, columns), dtype=wp.float32)


@wp.func
def table(a: FloatArray, rows: int, columns: int) -> FloatTable3:  # noqa: F811  (Warp overload)
    return wp.array(ptr=a.ptr, shape=(MANY, rows, columns), dtype=wp.float32)


@wp.func
def sin_cos(w: float) -> wp.vec2f:
    """sin and cos for 0 <= w <= pi / 2 (Taylor series). ``wp.sin`` and ``wp.cos`` use the stack for large arguments."""
    t = w * w
    s = 1.0 / 362880.0 - t * (1.0 / 39916800.0)
    s = 1.0 + t * (-1.0 / 6.0 + t * (1.0 / 120.0 + t * (-1.0 / 5040.0 + t * s)))
    c = 1.0 / 40320.0 + t * (-1.0 / 3628800.0 + t * (1.0 / 479001600.0))
    c = 1.0 + t * (-0.5 + t * (1.0 / 24.0 + t * (-1.0 / 720.0 + t * c)))
    return wp.vec2f(w * s, c)


@wp.func
def block_position(coord: Vec3Array, atom: int) -> wp.vec3f:
    x = wp.vec3f(0.0, 0.0, 0.0)
    if atom >= 0:
        x = coord[atom]
    return x


# =============================================================================
# Warp Kernels
# =============================================================================


@wp.func
def spread_bits(v: wp.uint32) -> wp.uint32:
    v = (v | (v << wp.uint32(16))) & wp.uint32(0x030000FF)
    v = (v | (v << wp.uint32(8))) & wp.uint32(0x0300F00F)
    v = (v | (v << wp.uint32(4))) & wp.uint32(0x030C30C3)
    return (v | (v << wp.uint32(2))) & wp.uint32(0x09249249)


@wp.func
def curve_bits(x: float) -> wp.uint32:
    return spread_bits(wp.uint32(wp.clamp(x / CURVE_CELL + 512.0, 0.0, 1023.0)))


@wp.kernel(enable_backward=False, module="unique")
def _curve_keys_kernel(
    coord: Vec3Array,
    numbers: NumberArray,
    structure_of_row: IntArray,
    structures: wp.array(dtype=wp.vec3i),
    keys: IntArray,
):
    """Place of every atom on a Morton curve around the first atom of its structure; padding atoms come last."""
    i = wp.tid()
    first = structures[structure_of_row[i]][0]
    r = coord[i] - wp.where(numbers[first] > wp.int64(0), coord[first], wp.vec3f())
    key = curve_bits(r[0]) | (curve_bits(r[1]) << wp.uint32(1)) | (curve_bits(r[2]) << wp.uint32(2))
    keys[i] = wp.where(numbers[i] > wp.int64(0), wp.int32(key), 0x7FFFFFFF)


@wp.kernel(enable_backward=False, module="unique")
def _sort_atoms_kernel(
    keys: IntArray,
    numbers: NumberArray,
    structure_of_row: IntArray,
    structures: wp.array(dtype=wp.vec3i),
    atoms: IntArray,
):
    """Rank sort of every structure's atoms by key, n^2 comparisons, without scratch memory or host synchronization."""
    i, lane = wp.tid()
    rows = structures[structure_of_row[i]]
    key = keys[i]
    rank = wp.int32(0)
    for j in range(rows[0] + lane, rows[1], RANK_THREADS):
        other = keys[j]
        rank += wp.where(other < key or (other == key and j < i), 1, 0)
    rank = wp.tile_sum(wp.tile(rank))[0]
    if lane == 0:
        atoms[BLOCK * rows[2] + rank] = wp.where(numbers[i] > wp.int64(0), i, -1)


@wp.kernel(enable_backward=False, module="unique")
def _place_atoms_kernel(
    numbers: NumberArray, structure_of_row: IntArray, structures: wp.array(dtype=wp.vec3i), atoms: IntArray
):
    """Blocks in the caller's order."""
    i = wp.tid()
    rows = structures[structure_of_row[i]]
    atoms[BLOCK * rows[2] + i - rows[0]] = wp.where(numbers[i] > wp.int64(0), i, -1)


@wp.kernel(enable_backward=False, module="unique")
def _block_neighbors_kernel(
    coord: Vec3Array,
    numbers: NumberArray,
    atoms: IntArray,
    block_rows: wp.array(dtype=wp.vec2i),
    capacity: wp.int32,
    cutoff2: wp.float32,
    entries: IntArray,
    counts: IntArray,
):
    b, t = wp.tid()
    end = block_rows[b][1]
    own = wp.vec4i()
    centers = BlockPositions()
    for i in range(BLOCK):
        own[i] = atoms[BLOCK * b + i]
        centers[i] = block_position(coord, own[i])
    found = wp.int32(0)
    for first in range(block_rows[b][0], end, THREADS * CANDIDATES):
        hits = Hits()
        n = wp.int32(0)
        for m in range(CANDIDATES):
            j = first + THREADS * m + t
            if j < end:
                x = coord[j]
                bits = wp.int32(0)
                for i in range(BLOCK):
                    r = x - centers[i]
                    bits |= wp.where(own[i] >= 0 and own[i] != j and wp.dot(r, r) < cutoff2, 1 << i, 0)
                hits[m] = wp.where(numbers[j] > wp.int64(0), bits, 0)
                n += wp.where(hits[m] != 0, 1, 0)
        ends = wp.tile_scan_inclusive(wp.tile(n))
        at = found + ends[t] - n
        for m in range(CANDIDATES):
            if hits[m] != 0:
                if at < capacity:
                    entries[b * capacity + at] = (first + THREADS * m + t) | (hits[m] << INDEX_BITS)
                at += 1
        found += ends[THREADS - 1]
    if t == 0:
        counts[b] = found


@wp.kernel(enable_backward=False, module="unique")
def _structure_sums_kernel(
    rows: wp.array(dtype=wp.float64), structures: wp.array(dtype=wp.vec3i), sums: wp.array(dtype=wp.float64)
):
    s, t = wp.tid()
    total = wp.float64(0.0)
    for i in range(structures[s][0] + t, structures[s][1], THREADS):
        total += rows[i]
    total = wp.tile_sum(wp.tile(total))[0]
    if t == 0:
        sums[s] = total


# =============================================================================
# Torch interface
# =============================================================================


def as_warp(x: Tensor, dtype=None):
    """The contiguous tensor ``x`` for a kernel launch, with the Warp vector type ``dtype`` as rows of vectors."""
    return wp.from_torch(x.detach(), return_ctype=True, dtype=dtype)


def launch(kernel, dim, inputs, device: torch.device, block_dim: int = THREADS) -> None:
    """Launch on PyTorch's current stream. Tensors among the ``inputs`` are passed as flat arrays."""
    inputs = [as_warp(x.view(-1)) if isinstance(x, Tensor) else x for x in inputs]
    wp.launch(
        kernel,
        dim=dim,
        inputs=inputs,
        block_dim=block_dim,
        stream=_get_stream(device),
        device=wp.device_from_torch(device),
    )


def fill_atom_blocks(blocks: AtomBlocks, coord: Tensor, cutoff: float, keys: Tensor | None = None) -> None:
    """Write the blocks and lists of the geometry ``coord`` (T, 3), float32, into the buffers of ``blocks``.

    ``keys`` (T,) int32 is work space for ordering the atoms along a space-filling curve; without it they keep their
    order, which is sufficient for small molecules."""
    device, numbers = coord.device, blocks.numbers
    x = as_warp(coord.contiguous(), wp.vec3f)
    layout = (blocks.structure_of_row, as_warp(blocks.structures, wp.vec3i))
    if keys is not None:
        launch(_curve_keys_kernel, blocks.real_rows, (x, numbers, *layout, keys), device, 256)
        dim = (blocks.real_rows, RANK_THREADS)
        launch(_sort_atoms_kernel, dim, (keys, numbers, *layout, blocks.atoms), device, RANK_THREADS)
    elif blocks.padded:
        launch(_place_atoms_kernel, blocks.real_rows, (numbers, *layout, blocks.atoms), device, 256)
    rows = as_warp(blocks.block_rows, wp.vec2i)
    launch(
        _block_neighbors_kernel,
        (blocks.counts.shape[0], THREADS),
        (x, numbers, blocks.atoms, rows, blocks.capacity, cutoff * cutoff, blocks.entries, blocks.counts),
        device,
    )


class _StructureSums(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows: Tensor, blocks: AtomBlocks) -> Tensor:
        ctx.structure_of_row = blocks.structure_of_row
        sums = torch.empty(blocks.structures.shape[0], dtype=torch.float64, device=rows.device)
        inputs = (rows.contiguous().double(), as_warp(blocks.structures, wp.vec3i), sums)
        launch(_structure_sums_kernel, (sums.shape[0], THREADS), inputs, rows.device)
        return sums.to(rows.dtype)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return grad.index_select(0, ctx.structure_of_row), None


def structure_sums(rows: Tensor, blocks: AtomBlocks) -> Tensor:
    """Sum of ``rows`` (T,) over the atoms of every structure, (B,), accumulated in float64; differentiable."""
    return _StructureSums.apply(rows, blocks)


def check_rows(blocks: AtomBlocks, *tables: tuple[Tensor, tuple[int, ...]]) -> None:
    """The kernels check no bounds: raise unless every tensor is float32 and has the given columns for the T rows."""
    rows = blocks.structure_of_row.shape[0]
    for x, columns in tables:
        if x.dtype != torch.float32 or x.shape != (rows, *columns):
            raise ValueError(f"expected float32 values of shape {(rows, *columns)}, got {x.dtype} {tuple(x.shape)}")


def row_buffer(blocks: AtomBlocks, columns: int, device: torch.device) -> Tensor:
    """Output (T, columns), float32, of a kernel that writes the rows of all block atoms; the other rows are zero."""
    out = torch.empty((blocks.structure_of_row.shape[0], columns), dtype=torch.float32, device=device)
    if blocks.padded:
        out.zero_()
    elif blocks.real_rows < out.shape[0]:
        out[blocks.real_rows :].zero_()
    return out

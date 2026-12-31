# type: ignore  # Warp kernel annotations (wp.array(dtype=...)) are not valid static types; as in conv_sv_2d_sp_wp.py

"""Full and short-range Coulomb energies from blocks of four atoms, without stored pairs (Warp).

Reference: ``LRCoulomb.coul_simple`` with ``subtract_sr=False``, and the short-range sum that ``SRCoulomb`` subtracts
(``aimnet.modules.lr``). For a pair function k(d) that vanishes beyond the listed pairs, and one weight g per structure
in the backward pass::

    phi_i = sum_j q_j k(d_ij)            E = sum_i q_i phi_i           (both directions of a pair, as coul_simple)
    dE/dq_i = 2 phi_i                    dE/dR_i = 2 q_i sum_j q_j k'(d_ij) (R_i - R_j) / d_ij

One pass over the pairs gives energy, potential and field, so the backward pass only scales them. ``coulomb_wp``
computes the full sum without blocks, for molecules of equal size.
"""

import torch
import warp as wp
from torch import Tensor
from torch.autograd.function import once_differentiable

from .atom_blocks_wp import (
    BLOCK,
    INDEX_BITS,
    INDEX_MASK,
    THREADS,
    AtomBlocks,
    BlockPositions,
    IntArray,
    NumberArray,
    Vec3Array,
    as_warp,
    block_position,
    check_rows,
    launch,
    row_buffer,
    structure_sums,
)

CHUNK = 16  # terms that a thread adds in float32 before it adds their sum in float64
Vec16 = wp.types.vector(16, wp.float32)
Vec16d = wp.types.vector(16, wp.float64)


@wp.func
def store_field(
    sums: Vec16d,  # [atom * 4 + (field, potential)]
    t: int,
    b: int,
    atoms: IntArray,
    q: wp.array(dtype=wp.float32),
    energy: wp.array(dtype=wp.float64),
    potential: wp.array(dtype=wp.float32),
    field: Vec3Array,
):
    totals = wp.tile_sum(wp.tile(sums), axis=1)
    if t < BLOCK:
        atom = atoms[BLOCK * b + t]
        n = 4 * (t & 3)
        charge = wp.float64(0.0)
        if atom >= 0:
            charge = wp.float64(q[atom])
        x = wp.vec3f(
            wp.float32(charge * totals[n]), wp.float32(charge * totals[n + 1]), wp.float32(charge * totals[n + 2])
        )
        if atom >= 0:
            energy[atom] = charge * totals[n + 3]
            potential[atom] = wp.float32(totals[n + 3])
            field[atom] = x


@wp.kernel(enable_backward=False, module="unique")
def _full_field_kernel(
    coord: Vec3Array,
    numbers: NumberArray,
    q: wp.array(dtype=wp.float32),
    atoms: IntArray,
    block_rows: wp.array(dtype=wp.vec2i),
    padded: wp.int32,
    energy: wp.array(dtype=wp.float64),
    potential: wp.array(dtype=wp.float32),
    field: Vec3Array,
):
    """k(d) = 1 / d for all pairs of a structure."""
    b, t = wp.tid()
    own = wp.vec4i()
    centers = BlockPositions()
    for i in range(BLOCK):
        own[i] = atoms[BLOCK * b + i]
        centers[i] = block_position(coord, own[i])
    part = Vec16()  # float32 sums of CHUNK terms
    sums = Vec16d()
    terms = wp.int32(0)
    for j in range(block_rows[b][0] + t, block_rows[b][1], THREADS):
        if padded == 0 or numbers[j] > wp.int64(0):
            x = coord[j]
            qj = q[j]
            for i in range(BLOCK):
                if own[i] != j:
                    r = x - centers[i]
                    inverse = 1.0 / wp.sqrt(wp.dot(r, r))
                    f = qj * inverse
                    c = f * inverse * inverse
                    part[4 * i] += c * r[0]
                    part[4 * i + 1] += c * r[1]
                    part[4 * i + 2] += c * r[2]
                    part[4 * i + 3] += f
            terms += 1
            if (terms & (CHUNK - 1)) == 0:
                for n in range(16):
                    sums[n] += wp.float64(part[n])
                part = Vec16()
    for n in range(16):
        sums[n] += wp.float64(part[n])
    store_field(sums, t, b, atoms, q, energy, potential, field)


@wp.kernel(enable_backward=False, module="unique")
def _short_range_field_kernel(
    coord: Vec3Array,
    q: wp.array(dtype=wp.float32),
    atoms: IntArray,
    entries: IntArray,
    counts: IntArray,
    capacity: wp.int32,
    rc_: wp.array(dtype=wp.float32),  # one element, not read on the host
    energy: wp.array(dtype=wp.float64),
    potential: wp.array(dtype=wp.float32),
    field: Vec3Array,
):
    """k(d) = exp(1 - 1 / (1 - (d / rc)^2)) / d for the listed pairs (``ops.exp_cutoff``)."""
    b, t = wp.tid()
    rc = rc_[0]
    near = t & 3
    center = block_position(coord, atoms[BLOCK * b + near])
    sums = wp.vec4f()
    for s in range(t >> 2, wp.min(counts[b], capacity), THREADS // BLOCK):
        e = entries[b * capacity + s]
        if (e >> (INDEX_BITS + near)) & 1:
            j = e & INDEX_MASK
            r = coord[j] - center
            d = wp.length(r)
            x = wp.min(d / rc, 1.0 - 1.0e-6)
            y = 1.0 / (1.0 - x * x)
            f = q[j] * wp.exp(1.0 - y) / d
            c = f * (1.0 / (d * d) + 2.0 * x * y * y / (rc * d))  # -q_j k'(d) / d
            sums += wp.vec4f(c * r[0], c * r[1], c * r[2], f)
    parts = Vec16d()
    for i in range(BLOCK):
        for m in range(4):
            parts[4 * i + m] = wp.where(near == i, wp.float64(sums[m]), wp.float64(0.0))
    store_field(parts, t, b, atoms, q, energy, potential, field)


@wp.kernel(enable_backward=False, module="unique")
def _field_backward_kernel(
    grad: wp.array(dtype=wp.float64),
    structure_of_row: IntArray,
    potential: wp.array(dtype=wp.float32),
    field: Vec3Array,
    grad_q: wp.array(dtype=wp.float32),
    grad_coord: Vec3Array,
):
    i = wp.tid()
    g = 2.0 * wp.float32(grad[structure_of_row[i]])
    grad_q[i] = g * potential[i]
    grad_coord[i] = g * field[i]


class _PairEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coord: Tensor, charges: Tensor, blocks: AtomBlocks, rc: Tensor | None) -> Tensor:
        check_rows(blocks, (coord, (3,)), (charges, ()))
        x, q = as_warp(coord.contiguous(), wp.vec3f), charges.contiguous()
        rows, device = coord.shape[0], coord.device
        energy = torch.zeros(rows, dtype=torch.float64, device=device)
        potential, field = row_buffer(blocks, 1, device), row_buffer(blocks, 3, device)
        outputs = (energy, potential, as_warp(field, wp.vec3f))
        dim = (blocks.counts.shape[0], THREADS)
        if rc is None:
            block_rows = as_warp(blocks.block_rows, wp.vec2i)
            inputs = (x, blocks.numbers, q, blocks.atoms, block_rows, int(blocks.padded), *outputs)
            launch(_full_field_kernel, dim, inputs, device)
        else:
            lists = (blocks.atoms, blocks.entries, blocks.counts, blocks.capacity)
            launch(_short_range_field_kernel, dim, (x, q, *lists, rc, *outputs), device)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(potential, field)
            ctx.structure_of_row = blocks.structure_of_row
        return structure_sums(energy, blocks)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):
        potential, field = ctx.saved_tensors
        grad_q, grad_coord = torch.empty_like(potential), torch.empty_like(field)
        inputs = (grad.to(torch.float64).contiguous(), ctx.structure_of_row, potential, as_warp(field, wp.vec3f))
        inputs += (grad_q, as_warp(grad_coord, wp.vec3f))
        launch(_field_backward_kernel, field.shape[0], inputs, field.device, 256)
        return grad_coord, grad_q.view(-1), None, None


def pair_energy(coord: Tensor, charges: Tensor, blocks: AtomBlocks, rc: Tensor | None = None) -> Tensor:
    """sum_ij q_i q_j k(d_ij) of every structure, (B,) float64, with k = 1 / d, or ``exp_cutoff(d, rc) / d`` if the
    cutoff ``rc`` is given (float32 scalar tensor). ``coord`` (T, 3) and ``charges`` (T,) float32; the result can be
    differentiated once in both."""
    return _PairEnergy.apply(coord, charges, blocks, rc)

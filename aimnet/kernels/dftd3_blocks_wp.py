# type: ignore  # Warp kernel annotations (wp.array(dtype=...)) are not valid static types; as in conv_sv_2d_sp_wp.py

"""DFT-D3(BJ) energy and forces without a neighbor matrix (Warp).

Reference: ``DFTD3`` (``aimnet.modules.lr``) with nvalchemi's kernels. In Angstrom and eV, for every atom i::

    CN_i     = sum_j f(r)                          f = 1 / (1 + exp(16 - y)),  y = 16 (R_i + R_j) / r
    W_i[p]   = exp(-4 (CN_i - ref[Z_i, p])^2) / sum_p exp(...)       over the valid reference systems p of element Z_i
    C6       = sum_pq W_i[p] W_j[q] c6[Z_i, Z_j, p, q]
    e(r)     = -C6 (s6 / (r^6 + R0^6) + s8 Q / (r^8 + R0^8)) S(r)    Q = 3 r4r2_i r4r2_j,  R0 = a1 sqrt(Q) + a2
    E        = sum_ij e / 2                  S: fifth-order switch from 1 to 0 between smoothing_on and smoothing_off
    F_i      = sum_j (e'(r) + (g_i + g_j) f'(r)) (R_j - R_i) / r                                    g_i = dE/dCN_i

Three passes over the pairs of a structure: CN and W, then e, e' and g, then the force through the coordination numbers.
Positions, elements and five weights per atom are read as needed, instead of a list of all pairs.

The reference normalizes the weights of p and q together. That is the same product if the reference systems with a
nonzero c6 are "valid for i" times "valid for j", which ``supports_tables`` checks. One thing is not reproduced: the
reference drops weights below exp(-12) times the largest one, which Grimme's program does not. This changes energies by
up to 6e-8 eV per atom and forces by about 1e-5 eV / Angstrom (5e-5 in random, crowded structures), the size of the
float32 rounding of a whole model.

``cutoff``: CN and the force through it count every pair closer than this, as the reference does with its neighbor list.
CN has no switching function, so the value is part of the potential; ``inf`` stands for all pairs.
"""

import torch
import warp as wp
from torch import Tensor

from aimnet import constants

from .atom_blocks_wp import (
    BLOCK,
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

REFERENCES = 5  # reference systems per element
Weights = wp.array(dtype=wp.types.vector(REFERENCES, wp.float32))
Vec5 = wp.types.vector(REFERENCES, wp.float32)
Vec12 = wp.types.vector(3 * BLOCK, wp.float32)
Vec20 = wp.types.vector(5 * BLOCK, wp.float32)
Table4 = wp.array4d(dtype=wp.float32)


# =============================================================================
# Warp Kernels
# =============================================================================


@wp.func
def counting(radii: float, r: float) -> wp.vec2f:
    """f and -f' / r of the coordination number for covalent radii with the sum ``radii``."""
    y = 16.0 * radii / r
    f = 1.0 / (1.0 + wp.exp(16.0 - y))
    return wp.vec2f(f, f * (1.0 - f) * y / (r * r))


@wp.kernel(enable_backward=False, module="unique")
def _coordination_kernel(
    coord: Vec3Array,
    numbers: NumberArray,
    atoms: IntArray,
    block_rows: wp.array(dtype=wp.vec2i),
    cutoff2: wp.float32,
    radius: wp.array(dtype=wp.float32),  # covalent radius of every element, Bohr
    bohr: wp.float32,
    cn_ref: Table4,  # (Z, Z, 5, 5)
    weights: Weights,  # (T, 2): W and dW / dCN
):
    b, t = wp.tid()
    own = wp.vec4i()
    centers = BlockPositions()
    radii = wp.vec4f()
    for i in range(BLOCK):
        own[i] = atoms[BLOCK * b + i]
        centers[i] = block_position(coord, own[i])
        if own[i] >= 0:
            radii[i] = bohr * radius[numbers[own[i]]]
    part = wp.vec4f()  # 64 partial sums per atom keep the float32 rounding of the many small terms near 4e-6
    for j in range(block_rows[b][0] + t, block_rows[b][1], THREADS):
        number = numbers[j]
        if number > wp.int64(0):
            x = coord[j]
            radius_j = bohr * radius[number]
            for i in range(BLOCK):
                r = x - centers[i]
                d2 = wp.dot(r, r)
                if own[i] >= 0 and own[i] != j and d2 < cutoff2 and d2 > 0.0:
                    part[i] += counting(radii[i] + radius_j, wp.sqrt(d2))[0]
    cn = wp.tile_sum(wp.tile(part), axis=1)
    if t < BLOCK:
        atom = atoms[BLOCK * b + t]
        if atom >= 0:
            z = wp.int32(numbers[atom])
            w = Vec5()
            slope = Vec5()
            top = wp.float32(-1.0e30)
            for p in range(REFERENCES):
                delta = cn[t & 3] - cn_ref[z, z, p, 0]
                if cn_ref[z, z, p, 0] >= 0.0:
                    top = wp.max(top, -4.0 * delta * delta)
            for p in range(REFERENCES):
                delta = cn[t & 3] - cn_ref[z, z, p, 0]
                if cn_ref[z, z, p, 0] >= 0.0:
                    w[p] = wp.exp(-4.0 * delta * delta - top)
                    slope[p] = -8.0 * delta
            total = w[0] + w[1] + w[2] + w[3] + w[4]
            w = w / total
            mean = wp.dot(w, slope)
            for p in range(REFERENCES):
                slope[p] = w[p] * (slope[p] - mean)
            weights[2 * atom] = w
            weights[2 * atom + 1] = slope


@wp.kernel(enable_backward=False, module="unique")
def _dispersion_kernel(
    coord: Vec3Array,
    numbers: NumberArray,
    atoms: IntArray,
    block_rows: wp.array(dtype=wp.vec2i),
    limit2: wp.float32,
    weights: Weights,
    c6: Table4,  # Hartree Bohr^6
    r4r2: wp.array(dtype=wp.float32),  # Bohr
    units: wp.vec2f,  # Hartree Bohr^6 in eV Angstrom^6, Bohr in Angstrom
    damping: wp.vec4f,  # s6, s8, a1, a2 in Angstrom
    smoothing: wp.vec2f,  # smoothing_on, 1 / width (0: no switching function)
    forces: wp.int32,
    energy: wp.array(dtype=wp.float64),  # (T,) sum_j e(r_ij)
    dcn: wp.array(dtype=wp.float32),  # (T,) g
    force: Vec3Array,  # (T,)
):
    b, t = wp.tid()
    near = t & 3  # a thread owns one atom of the block and every sixteenth partner
    atom = atoms[BLOCK * b + near]
    center = block_position(coord, atom)
    zi = wp.int32(0)
    wi = Vec5()
    si = Vec5()
    if atom >= 0:
        zi = wp.int32(numbers[atom])
        wi = weights[2 * atom]
        si = weights[2 * atom + 1]
    sums = Vec5()  # force, dE/dCN, energy
    for j in range(block_rows[b][0] + (t >> 2), block_rows[b][1], THREADS // BLOCK):
        r = coord[j] - center
        d2 = wp.dot(r, r)
        if atom >= 0 and d2 < limit2 and d2 > 0.0 and j != atom:
            zj = wp.int32(numbers[j])
            if zj > 0:
                wj = weights[2 * j]
                value = wp.float32(0.0)
                slope = wp.float32(0.0)
                for p in range(REFERENCES):
                    row = wp.float32(0.0)
                    for n in range(REFERENCES):
                        row += wj[n] * c6[zi, zj, p, n]
                    value += wi[p] * row
                    slope += si[p] * row
                root = wp.sqrt(3.0 * r4r2[zi] * r4r2[zj]) * units[1]  # sqrt(Q), Angstrom
                r0 = damping[2] * root + damping[3]
                r02 = r0 * r0
                d4 = d2 * d2
                e6 = 1.0 / (d4 * d2 + r02 * r02 * r02)
                e8 = 1.0 / (d4 * d4 + r02 * r02 * r02 * r02)
                c8 = damping[1] * root * root * e8
                damped = damping[0] * e6 + c8
                damped_slope = -d4 * (6.0 * damping[0] * e6 * e6 + 8.0 * c8 * e8 * d2)  # derivative / r
                d = wp.sqrt(d2)
                u = wp.clamp((d - smoothing[0]) * smoothing[1], 0.0, 1.0)
                s = 1.0 - u * u * u * (10.0 + u * (6.0 * u - 15.0))
                s_slope = -30.0 * u * u * (1.0 - u) * (1.0 - u) * smoothing[1] / d
                f = -units[0] * value * (s * damped_slope + damped * s_slope)
                sums += Vec5(
                    f * r[0], f * r[1], f * r[2], -units[0] * slope * damped * s, -units[0] * value * damped * s
                )
    parts = Vec20()
    for i in range(BLOCK):
        for m in range(5):
            parts[5 * i + m] = wp.where(near == i, sums[m], 0.0)
    totals = wp.tile_sum(wp.tile(parts), axis=1)
    if t < BLOCK:
        n = 5 * near
        x = wp.vec3f(totals[n], totals[n + 1], totals[n + 2])
        g = totals[n + 3]
        e = totals[n + 4]
        if atom >= 0:
            energy[atom] = wp.float64(e)
            if forces != 0:
                force[atom] = x
                dcn[atom] = g


@wp.kernel(enable_backward=False, module="unique")
def _coordination_force_kernel(
    coord: Vec3Array,
    numbers: NumberArray,
    atoms: IntArray,
    block_rows: wp.array(dtype=wp.vec2i),
    cutoff2: wp.float32,
    radius: wp.array(dtype=wp.float32),
    bohr: wp.float32,
    dcn: wp.array(dtype=wp.float32),
    force: Vec3Array,
):
    b, t = wp.tid()
    own = wp.vec4i()
    centers = BlockPositions()
    radii = wp.vec4f()
    g = wp.vec4f()
    for i in range(BLOCK):
        own[i] = atoms[BLOCK * b + i]
        centers[i] = block_position(coord, own[i])
        if own[i] >= 0:
            radii[i] = bohr * radius[numbers[own[i]]]
            g[i] = dcn[own[i]]
    sums = Vec12()
    for j in range(block_rows[b][0] + t, block_rows[b][1], THREADS):
        number = numbers[j]
        if number > wp.int64(0):
            x = coord[j]
            radius_j = bohr * radius[number]
            gj = dcn[j]
            for i in range(BLOCK):
                r = x - centers[i]
                d2 = wp.dot(r, r)
                if own[i] >= 0 and own[i] != j and d2 < cutoff2 and d2 > 0.0:
                    c = -(g[i] + gj) * counting(radii[i] + radius_j, wp.sqrt(d2))[1]
                    sums[3 * i] += c * r[0]
                    sums[3 * i + 1] += c * r[1]
                    sums[3 * i + 2] += c * r[2]
    totals = wp.tile_sum(wp.tile(sums), axis=1)
    if t < BLOCK:
        atom = atoms[BLOCK * b + t]
        n = 3 * (t & 3)
        x = wp.vec3f(totals[n], totals[n + 1], totals[n + 2])
        if atom >= 0:
            force[atom] = force[atom] + x


# =============================================================================
# Torch interface
# =============================================================================


def supports_tables(c6: Tensor, cn_ref: Tensor) -> bool:
    """Check on the host that C6 is reciprocal and that the two atoms' weights separate."""
    c6, cn_ref = c6.detach().cpu(), cn_ref.detach().cpu()
    n = c6.shape[0]
    if c6.shape != (n, n, REFERENCES, REFERENCES) or cn_ref.shape != c6.shape:
        return False
    if c6.dtype != torch.float32 or cn_ref.dtype != torch.float32:
        return False
    # Each force uses just one direction of a pair, whereas the energy averages both.
    physical = c6[1:, 1:]
    if not torch.equal(physical, physical.permute(1, 0, 3, 2)):
        return False
    z = torch.arange(n, device=c6.device)
    ref = cn_ref[z, z, :, 0]  # (Z, 5)
    valid = ref >= 0
    pairs = valid[:, None, :, None] & valid[None, :, None, :]
    same = cn_ref == ref[:, None, :, None]
    # Element 0 is padding. A zero c6 inside the product would be excluded by the reference's normalization.
    return bool(((c6 != 0) == pairs)[1:, 1:].all() and (same | ~pairs)[1:, 1:].all() and valid[1:, 0].all())


@torch.no_grad()
def dftd3_energy_forces(
    coord: Tensor,
    blocks: AtomBlocks,
    cutoff: float,
    *,
    rcov: Tensor,
    r4r2: Tensor,
    c6: Tensor,
    cn_ref: Tensor,
    s6: float,
    s8: float,
    a1: float,
    a2: float,
    smoothing_on: float,
    smoothing_off: float,
    forces: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Energy (B,) float64 in eV and forces (T, 3) float32 in eV / Angstrom.

    ``coord`` (T, 3) float32 in Angstrom; tables and ``a2`` in atomic units as in ``DFTD3``."""
    check_rows(blocks, (coord, (3,)))
    device, dim = coord.device, (blocks.counts.shape[0], THREADS)
    x, block_rows = as_warp(coord.contiguous(), wp.vec3f), as_warp(blocks.block_rows, wp.vec2i)
    geometry = (x, blocks.numbers, blocks.atoms, block_rows)
    weights = torch.empty((coord.shape[0], 2, REFERENCES), dtype=torch.float32, device=device)
    as_weights = as_warp(weights.view(-1, REFERENCES), Vec5)
    counted = (cutoff * cutoff, rcov, constants.Bohr)
    launch(_coordination_kernel, dim, (*geometry, *counted, as_warp(cn_ref), as_weights), device)
    # Without a switching function the reference counts every listed pair.
    switched = smoothing_on < smoothing_off
    limit = min(cutoff, smoothing_off) if switched else cutoff
    energy = torch.zeros(coord.shape[0], dtype=torch.float64, device=device)
    dcn, force = row_buffer(blocks, 1, device), row_buffer(blocks, 3, device)
    parameters = (
        wp.vec2f(constants.Hartree * constants.Bohr**6, constants.Bohr),
        wp.vec4f(s6, s8, a1, a2 * constants.Bohr),
        wp.vec2f(smoothing_on, 1.0 / (smoothing_off - smoothing_on) if switched else 0.0),
    )
    outputs = (int(forces), energy, dcn, as_warp(force, wp.vec3f))
    pairs = (limit * limit, as_weights, as_warp(c6), r4r2)
    launch(_dispersion_kernel, dim, (*geometry, *pairs, *parameters, *outputs), device)
    if forces:
        launch(_coordination_force_kernel, dim, (*geometry, *counted, dcn, as_warp(force, wp.vec3f)), device)
    return 0.5 * structure_sums(energy, blocks), force if forces else None

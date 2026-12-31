# type: ignore  # Warp kernel annotations (wp.array(dtype=...)) are not valid static types; as in conv_sv_2d_sp_wp.py

"""Network input of an AIMNet2 message pass, evaluated on blocks of four atoms (Warp).

Reference: ``AEVSV`` followed by the two ``ConvSV`` modules of ``AIMNet2`` (``_prepare_in_a``, ``_prepare_in_aq``) for
16 channels, 16 radial functions and 12 vector combinations. With d = |R_j - R_i|, u = (R_j - R_i) / d::

    g(d)        = exp(-eta (d - mu_g)^2) (cos(pi d / rc) + 1) / 2
    s_i[c, g]   = sum_j a_j[c, g] g(d_ij)               p_i[c, g] = sum_j a_j[c, g] g(d_ij) u_ij
    v_i[c, h]   = sum_g w[c, g, h] p_i[c, g]            f_i[c, h] = |v_i[c, h]|^2
    input_i     = a_i | s_i | f_i | q_i | the same s and f with the charge q_j in place of a_j

Basis functions, unit vectors and distances are not stored: both directions evaluate them for 64 pairs at a time in
shared memory (see ``atom_blocks_wp``). Backward (analytic, first order), with the gradient G of the input::

    S_i[c, g] = G[s_i[c, g]]        P_i[c, g] = sum_h 2 w[c, g, h] G[f_i[c, h]] v_i[c, h]        (conv_adjoint)
    dL/da_i   = G[a_i] + sum_j g(d) (S_j - u . P_j)
    dL/dR_i   = -sum_j d/dr of sum_cg g(d) (a_j S_i + a_i S_j + u . (a_j P_i - a_i P_j))       at fixed features

The sums over the channels and radial functions of a pair are split over the 64 threads of the block: a thread
accumulates one radial function for four channels and all four atoms.
"""

import torch
import warp as wp
from torch import Tensor
from torch.autograd.function import once_differentiable

from .atom_blocks_wp import (
    BLOCK,
    INDEX_BITS,
    INDEX_MASK,
    STAGE,
    THREADS,
    AtomBlocks,
    FloatArray,
    FloatTable,
    FloatTable3,
    IntArray,
    Vec3Array,
    as_warp,
    block_position,
    check_rows,
    launch,
    row_buffer,
    sin_cos,
    table,
)

CHANNELS, RADIAL, COMBINATIONS = 16, 16, 12
FEATURES = CHANNELS * RADIAL
# Columns of the network input
SCALAR, VECTOR = FEATURES, 2 * FEATURES
CHARGE = VECTOR + CHANNELS * COMBINATIONS
CHARGE_SCALAR, CHARGE_VECTOR = CHARGE + 1, CHARGE + 1 + RADIAL
WIDTH = CHARGE_VECTOR + COMBINATIONS
SUMS = FEATURES + RADIAL  # pair sums per atom; the last RADIAL ones belong to the charges
SAVED = CHANNELS + 1  # saved vector features v: [atom][x, y, z][combination][channel, charges last]
# Shared memory, [pair][value]. Odd row lengths spread the threads' accesses over the memory banks.
UNIT = RADIAL  # radial functions first, then the unit vector and the values below
NEAR_CHARGE, FORWARD_ENTRY, FORWARD_ROW = UNIT + 3, UNIT + 4, UNIT + 5
INVERSE, BACKWARD_CHARGE, BACKWARD_ENTRY = UNIT + 3, UNIT + 4, UNIT + 5
SLOPE = UNIT + 6
BACKWARD_ROW = SLOPE + RADIAL + 1
VECTOR_ROW = 3 * 4 + 1

Shifts = wp.types.vector(RADIAL, wp.float32)
Vec5 = wp.types.vector(5, wp.float32)
Vec6 = wp.types.vector(6, wp.float32)
Vec12 = wp.types.vector(12, wp.float32)
Vec16 = wp.types.vector(16, wp.float32)
Rows16 = wp.types.matrix((4 * BLOCK, 4), wp.float32)


@wp.func
def four_channels(a: FloatTable, atom: int, first: int) -> wp.vec4f:
    """One radial function of four consecutive channels."""
    return wp.vec4f(a[atom, first], a[atom, first + RADIAL], a[atom, first + 2 * RADIAL], a[atom, first + 3 * RADIAL])


# =============================================================================
# Forward
# =============================================================================


@wp.func
def store_vectors(
    atom: int,
    column: int,
    c: int,
    h: int,
    x: wp.vec4f,
    y: wp.vec4f,
    z: wp.vec4f,
    save: int,
    out: FloatTable,
    v: FloatTable3,
):
    for m in range(4):
        out[atom, column + m] = x[m] * x[m] + y[m] * y[m] + z[m] * z[m]
        if save != 0:
            v[atom, h + m, c] = x[m]
            v[atom, COMBINATIONS + h + m, c] = y[m]
            v[atom, 2 * COMBINATIONS + h + m, c] = z[m]


@wp.func
def combine_features(sums: Vec12, w: FloatTable3, t: int, atom: int, save: int, out: FloatTable, v: FloatTable3):
    """Vector features of one atom. Thread t: channel t % 16, combinations 4 (t // 16) ... + 3."""
    p = wp.tile_empty(
        shape=(THREADS, VECTOR_ROW), dtype=wp.float32, storage="shared"
    )  # [thread][axis * 4 + channel % 4]
    wp.tile_scatter_masked(p, 0, 0, 0.0, False)  # writes nothing: a barrier for the readers of the previous atom
    wp.tile_assign(wp.tile_transpose(p), wp.tile(sums), offset=(0, 0))
    c = t & 15
    h = 4 * ((t >> 4) & 3)
    if h < COMBINATIONS and atom >= 0:
        k = c & 3
        first = RADIAL * (c >> 2)
        x = wp.vec4f()
        y = wp.vec4f()
        z = wp.vec4f()
        for g0 in range(wp.int32(0), RADIAL, 4):
            for m in range(4):
                g = g0 + m
                f = wp.vec4f(w[g, h, c], w[g, h + 1, c], w[g, h + 2, c], w[g, h + 3, c])
                x += p[first + g, k] * f
                y += p[first + g, 4 + k] * f
                z += p[first + g, 8 + k] * f
        store_vectors(atom, VECTOR + c * COMBINATIONS + h, c, h, x, y, z, save, out, v)


@wp.func
def combine_charges(
    parts: Vec16,
    w: FloatTable,
    t: int,
    b: int,
    atoms: IntArray,
    q: FloatArray,
    save: int,
    out: FloatTable,
    v: FloatTable3,
):
    """Charge columns of the block. Four threads summed every radial function, each with a part of the entries."""
    p = wp.tile(parts)  # [atom * 4 + (x, y, z, scalar)][thread]
    i = (t >> 4) & 3
    g = t & 15
    y = wp.vec4f()
    for m in range(4):
        n = g + RADIAL * m
        y += wp.vec4f(p[4 * i, n], p[4 * i + 1, n], p[4 * i + 2, n], p[4 * i + 3, n])
    atom = atoms[BLOCK * b + i]
    if atom >= 0:
        out[atom, CHARGE_SCALAR + g] = y[3]
        if g == 0:
            out[atom, CHARGE] = q[atom]
    u = wp.tile(wp.vec3f(y[0], y[1], y[2]))  # [axis][radial function + 16 * atom]
    if t < 3 * BLOCK:
        i = (t & 15) // 3
        h = 4 * ((t & 15) % 3)
        atom = atoms[BLOCK * b + i]
        if atom >= 0:
            sx = wp.vec4f()
            sy = wp.vec4f()
            sz = wp.vec4f()
            for g in range(RADIAL):
                f = wp.vec4f(w[g, h], w[g, h + 1], w[g, h + 2], w[g, h + 3])
                sx += u[0, i * RADIAL + g] * f
                sy += u[1, i * RADIAL + g] * f
                sz += u[2, i * RADIAL + g] * f
            store_vectors(atom, CHARGE_VECTOR + h, CHANNELS, h, sx, sy, sz, save, out, v)


@wp.kernel(enable_backward=False, launch_bounds=(THREADS, 6), module="unique")
def _conv_forward_kernel(
    coord: Vec3Array,  # (T,)
    atoms: IntArray,  # (n * 4,)
    entries: IntArray,  # (n * capacity,)
    counts: IntArray,  # (n,)
    capacity: wp.int32,
    a_: FloatArray,  # (T, 16 channels, 16 radial functions)
    q: FloatArray,  # (T,)
    w_: FloatArray,  # (16 radial functions, 12 combinations, 16 channels)
    wq_: FloatArray,  # (16 radial functions, 12 combinations)
    eta: wp.float32,
    rc: wp.float32,
    shifts: Shifts,
    charges: wp.int32,  # 0: only the columns before CHARGE
    save: wp.int32,  # 0: do not write v
    width: wp.int32,
    out_: FloatArray,  # (T, width)
    v_: FloatArray,  # (T, 3 axes, 12 combinations, 17)
):
    b, t = wp.tid()
    a = table(a_, FEATURES)
    w = table(w_, COMBINATIONS, CHANNELS)
    out = table(out_, width)
    v = table(v_, 3 * COMBINATIONS, SAVED)
    k = t >> 2  # the pair that this thread evaluates in every stage: list entry k, block atom near
    near = t & 3
    g = t & 15  # what it accumulates: radial function g of four channels, for all four atoms
    part = (t >> 4) & 3
    first = 4 * RADIAL * part + g
    center = block_position(coord, atoms[BLOCK * b + near])
    sums = wp.mat44f()  # [atom][channel]
    px = wp.mat44f()
    py = wp.mat44f()
    pz = wp.mat44f()
    pq = wp.mat44f()  # [atom][x, y, z, scalar]
    stage = wp.tile_empty(shape=(THREADS, FORWARD_ROW), dtype=wp.float32, storage="shared")
    radial_rows = wp.tile_view(wp.tile_transpose(stage), offset=(0, 0), shape=(RADIAL, THREADS))
    other_rows = wp.tile_view(wp.tile_transpose(stage), offset=(UNIT, 0), shape=(5, THREADS))
    total = wp.min(counts[b], capacity)
    for s in range(wp.int32(0), total, STAGE):
        e = wp.int32(0)
        if s + k < total:
            e = entries[b * capacity + s + k]
        on = (e >> (INDEX_BITS + near)) & 1
        # Zero without a pair: an unused place of the list reads row 0, where a padding atom may have any coordinates.
        r = wp.where(on != 0, coord[e & INDEX_MASK] - center, wp.vec3f())
        d = wp.sqrt(wp.where(on != 0, wp.dot(r, r), 1.0))
        half = sin_cos(1.5707963267948966 * (1.0 - wp.min(d, rc) / rc))[0]
        fc = wp.where(on != 0, half * half, 0.0)
        values = Vec16()
        for m in range(RADIAL):
            z = d - shifts[m]
            values[m] = wp.exp(-eta * z * z) * fc
        qj = wp.float32(0.0)
        if charges != 0 and e != 0:  # not for an unused place either: the charge of row 0 may be NaN
            qj = q[e & INDEX_MASK]
        inv = 1.0 / d
        wp.tile_scatter_masked(stage, 0, 0, 0.0, False)  # writes nothing: a barrier for the readers of the last stage
        others = Vec5(r[0] * inv, r[1] * inv, r[2] * inv, qj, wp.cast(e, wp.float32))
        wp.tile_assign(other_rows, wp.tile(others), offset=(0, 0))
        wp.tile_assign(radial_rows, wp.tile(values), offset=(0, 0))
        for k0 in range(wp.int32(0), STAGE, 4):
            bits = wp.vec4i()
            aj = wp.mat44f()
            for m in range(4):
                e = wp.cast(stage[BLOCK * (k0 + m), FORWARD_ENTRY], wp.int32)
                bits[m] = e >> INDEX_BITS
                aj[m] = four_channels(a, e & INDEX_MASK, first)
            for m in range(4):
                n = (k0 + m) * BLOCK
                for i in range(BLOCK):
                    if (bits[m] >> i) & 1:
                        f = stage[n + i, g]
                        sums[i] += f * aj[m]
                        px[i] += (f * stage[n + i, UNIT]) * aj[m]
                        py[i] += (f * stage[n + i, UNIT + 1]) * aj[m]
                        pz[i] += (f * stage[n + i, UNIT + 2]) * aj[m]
            if charges != 0:  # the four threads of a radial function share the entries
                n = (k0 + part) * BLOCK
                qj = stage[n, NEAR_CHARGE]
                for i in range(BLOCK):
                    f = qj * stage[n + i, g]
                    pq[i] += wp.vec4f(f * stage[n + i, UNIT], f * stage[n + i, UNIT + 1], f * stage[n + i, UNIT + 2], f)
    for i in range(BLOCK):
        atom = atoms[BLOCK * b + i]
        if atom >= 0:
            own = four_channels(a, atom, first)
            for m in range(4):
                out[atom, first + m * RADIAL] = own[m]
                out[atom, SCALAR + first + m * RADIAL] = sums[i, m]
        vx = px[i]
        vy = py[i]
        vz = pz[i]
        p = Vec12(vx[0], vx[1], vx[2], vx[3], vy[0], vy[1], vy[2], vy[3], vz[0], vz[1], vz[2], vz[3])
        combine_features(p, w, t, atom, save, out, v)
    if charges != 0:
        parts = Vec16()
        for i in range(BLOCK):
            for m in range(4):
                parts[4 * i + m] = pq[i, m]
        combine_charges(parts, table(wq_, COMBINATIONS), t, b, atoms, q, save, out, v)


# =============================================================================
# Backward
# =============================================================================


@wp.func
def store_adjoint(p: FloatTable3, atom: int, n: int, scalar: float, x: wp.vec3f):
    p[atom, 0, n] = scalar
    p[atom, 1, n] = x[0]
    p[atom, 2, n] = x[1]
    p[atom, 3, n] = x[2]


@wp.kernel(enable_backward=False, module="unique")
def _conv_adjoint_kernel(
    grad_: FloatArray,  # (T, width) gradient of the network input
    v_: FloatArray,
    w_: FloatArray,  # (16 channels, 16 radial functions, 12 combinations)
    wq_: FloatArray,
    charges: wp.int32,
    width: wp.int32,
    p_: FloatArray,  # (T, (scalar, x, y, z), 272) gradient of the pair sums
):
    atom, t = wp.tid()
    grad = table(grad_, width)
    w = table(w_, RADIAL, COMBINATIONS)
    v = table(v_, 3 * COMBINATIONS, SAVED)
    p = table(p_, 4, SUMS)
    g = t & 15
    for m in range(4):
        c = 4 * ((t >> 4) & 3) + m
        x = wp.vec3f()
        for h in range(COMBINATIONS):
            f = 2.0 * w[c, g, h] * grad[atom, VECTOR + c * COMBINATIONS + h]
            x += f * wp.vec3f(v[atom, h, c], v[atom, COMBINATIONS + h, c], v[atom, 2 * COMBINATIONS + h, c])
        store_adjoint(p, atom, RADIAL * c + g, grad[atom, SCALAR + RADIAL * c + g], x)
    if charges != 0 and t < RADIAL:
        wq = table(wq_, COMBINATIONS)
        x = wp.vec3f()
        for h in range(COMBINATIONS):
            f = 2.0 * wq[g, h] * grad[atom, CHARGE_VECTOR + h]
            x += f * wp.vec3f(
                v[atom, h, CHANNELS], v[atom, COMBINATIONS + h, CHANNELS], v[atom, 2 * COMBINATIONS + h, CHANNELS]
            )
        store_adjoint(p, atom, FEATURES + g, grad[atom, CHARGE_SCALAR + g], x)


@wp.func
def load_adjoint(p: FloatTable3, atom: int, n: int) -> wp.vec4f:
    """(x, y, z, scalar) of pair sum n"""
    return wp.vec4f(p[atom, 1, n], p[atom, 2, n], p[atom, 3, n], p[atom, 0, n])


@wp.func
def pair_gradient(value: float, slope: float, u: wp.vec3f, inv: float, scalar: float, x: wp.vec3f) -> wp.vec4f:
    """d/dr of g(d) (scalar + u . x), where g has the given value and slope at d = 1 / inv."""
    dot = wp.dot(x, u)
    tangential = value * inv
    radial = slope * (scalar + dot) - tangential * dot
    r = radial * u + tangential * x
    return wp.vec4f(r[0], r[1], r[2], 0.0)


@wp.kernel(enable_backward=False, launch_bounds=(THREADS, 4), module="unique")
def _conv_backward_kernel(
    coord: Vec3Array,
    atoms: IntArray,
    entries: IntArray,
    counts: IntArray,
    capacity: wp.int32,
    a_: FloatArray,
    q: FloatArray,
    p_: FloatArray,  # (T, 4, 272) from _conv_adjoint_kernel
    grad_: FloatArray,  # (T, width)
    eta: wp.float32,
    rc: wp.float32,
    shifts: Shifts,
    charges: wp.int32,
    width: wp.int32,
    grad_a_: FloatArray,  # (T, 256)
    grad_q: FloatArray,  # (T,)
    grad_coord: Vec3Array,  # (T,)
):
    b, t = wp.tid()
    a = table(a_, FEATURES)
    p = table(p_, 4, SUMS)
    grad = table(grad_, width)
    grad_a = table(grad_a_, FEATURES)
    pair = t >> 2
    near = t & 3
    g = t & 15
    part = t >> 4
    first = 4 * RADIAL * part + g
    center = block_position(coord, atoms[BLOCK * b + near])
    ai = wp.mat44f()  # [atom][channel]
    sums = wp.mat44f()
    pi = Rows16()  # [atom * 4 + channel][x, y, z, scalar]
    qi = wp.vec4f()
    pqi = wp.mat44f()  # [atom][x, y, z, scalar]
    f = wp.mat44f()  # [atom][x, y, z, charge]: this thread's part of the gradients
    for i in range(BLOCK):
        atom = atoms[BLOCK * b + i]
        if atom >= 0:
            ai[i] = four_channels(a, atom, first)
            for m in range(4):
                pi[4 * i + m] = load_adjoint(p, atom, first + m * RADIAL)
            if charges != 0:
                pqi[i] = load_adjoint(p, atom, FEATURES + g)
                qi[i] = q[atom]
    stage = wp.tile_empty(shape=(THREADS, BACKWARD_ROW), dtype=wp.float32, storage="shared")
    value_rows = wp.tile_view(wp.tile_transpose(stage), offset=(0, 0), shape=(RADIAL, THREADS))
    other_rows = wp.tile_view(wp.tile_transpose(stage), offset=(UNIT, 0), shape=(6, THREADS))
    slope_rows = wp.tile_view(wp.tile_transpose(stage), offset=(SLOPE, 0), shape=(RADIAL, THREADS))
    total = wp.min(counts[b], capacity)
    for s in range(wp.int32(0), total, STAGE):
        e = wp.int32(0)
        if s + pair < total:
            e = entries[b * capacity + s + pair]
        on = (e >> (INDEX_BITS + near)) & 1
        # Zero without a pair: an unused place of the list reads row 0, where a padding atom may have any coordinates.
        r = wp.where(on != 0, coord[e & INDEX_MASK] - center, wp.vec3f())
        d = wp.sqrt(wp.where(on != 0, wp.dot(r, r), 1.0))
        half = sin_cos(1.5707963267948966 * (1.0 - wp.min(d, rc) / rc))
        fc = wp.where(on != 0, half[0] * half[0], 0.0)
        dfc = wp.where(on != 0, -(3.14159265358979 / rc) * half[0] * half[1], 0.0)
        qj = wp.float32(0.0)
        if charges != 0:
            qj = q[e & INDEX_MASK]
        inv = 1.0 / d
        wp.tile_scatter_masked(stage, 0, 0, 0.0, False)  # writes nothing: a barrier for the readers of the last stage
        others = Vec6(r[0] * inv, r[1] * inv, r[2] * inv, inv, qj, wp.cast(e, wp.float32))
        wp.tile_assign(other_rows, wp.tile(others), offset=(0, 0))
        values = Vec16()
        slopes = Vec16()
        for m in range(RADIAL):
            z = d - shifts[m]
            ex = wp.exp(-eta * z * z)
            values[m] = ex * fc
            slopes[m] = -2.0 * eta * z * (ex * fc) + ex * dfc
        wp.tile_assign(value_rows, wp.tile(values), offset=(0, 0))
        wp.tile_assign(slope_rows, wp.tile(slopes), offset=(0, 0))
        stop = wp.min(STAGE, total - s)
        for k in range(wp.int32(0), stop):
            e = wp.cast(stage[BLOCK * k, BACKWARD_ENTRY], wp.int32)
            j = e & INDEX_MASK
            aj = four_channels(a, j, first)
            pj = wp.mat44f()
            for m in range(4):
                pj[m] = load_adjoint(p, j, first + m * RADIAL)
            n = k * BLOCK
            for i in range(BLOCK):
                if (e >> (INDEX_BITS + i)) & 1:
                    u = wp.vec3f(stage[n + i, UNIT], stage[n + i, UNIT + 1], stage[n + i, UNIT + 2])
                    value = stage[n + i, g]
                    gx = -value * u[0]
                    gy = -value * u[1]
                    gz = -value * u[2]
                    c = wp.float32(0.0)
                    cx = wp.float32(0.0)
                    cy = wp.float32(0.0)
                    cz = wp.float32(0.0)
                    for m in range(4):  # one product per line: the compiler fuses them into multiply-adds
                        sums[i, m] += value * pj[m, 3]
                        sums[i, m] += gx * pj[m, 0]
                        sums[i, m] += gy * pj[m, 1]
                        sums[i, m] += gz * pj[m, 2]
                        c += aj[m] * pi[4 * i + m, 3]
                        c += ai[i, m] * pj[m, 3]
                        cx += aj[m] * pi[4 * i + m, 0]
                        cx -= ai[i, m] * pj[m, 0]
                        cy += aj[m] * pi[4 * i + m, 1]
                        cy -= ai[i, m] * pj[m, 1]
                        cz += aj[m] * pi[4 * i + m, 2]
                        cz -= ai[i, m] * pj[m, 2]
                    slope = stage[n + i, SLOPE + g]
                    f[i] += pair_gradient(value, slope, u, stage[n + i, INVERSE], c, wp.vec3f(cx, cy, cz))
        if charges != 0:  # the four threads of a radial function share the entries
            for k in range(part, stop, 4):
                e = wp.cast(stage[BLOCK * k, BACKWARD_ENTRY], wp.int32)
                pqj = load_adjoint(p, e & INDEX_MASK, FEATURES + g)
                qj = stage[BLOCK * k, BACKWARD_CHARGE]
                n = k * BLOCK
                for i in range(BLOCK):
                    if (e >> (INDEX_BITS + i)) & 1:
                        u = wp.vec3f(stage[n + i, UNIT], stage[n + i, UNIT + 1], stage[n + i, UNIT + 2])
                        value = stage[n + i, g]
                        slope = stage[n + i, SLOPE + g]
                        mix = qj * pqi[i] - qi[i] * pqj
                        c = qj * pqi[i, 3] + qi[i] * pqj[3]
                        f[i] += pair_gradient(
                            value, slope, u, stage[n + i, INVERSE], c, wp.vec3f(mix[0], mix[1], mix[2])
                        )
                        f[i, 3] += value * (pqj[3] - (u[0] * pqj[0] + u[1] * pqj[1] + u[2] * pqj[2]))
    parts = Vec16()
    for i in range(BLOCK):
        atom = atoms[BLOCK * b + i]
        if atom >= 0:
            for m in range(4):
                n = first + m * RADIAL
                grad_a[atom, n] = grad[atom, n] + sums[i, m]
        for m in range(4):
            parts[4 * i + m] = f[i, m]
    totals = wp.tile_sum(wp.tile(parts), axis=1)
    if t < BLOCK:
        atom = atoms[BLOCK * b + t]
        n = 4 * (t & 3)
        force = wp.vec3f(-totals[n], -totals[n + 1], -totals[n + 2])
        dq = totals[n + 3]
        if atom >= 0:
            grad_coord[atom] = force
            if charges != 0:
                grad_q[atom] = grad[atom, CHARGE] + dq


# =============================================================================
# Autograd Function
# =============================================================================


def supports_convolutions(conv_a, conv_q, aev) -> bool:
    """Whether the kernels' fixed sizes and data types fit these modules."""
    tensors = (conv_a.agh, conv_q.agh, aev.eta_s, aev.rc_s, aev.shifts_s)
    return (
        conv_a.agh.shape == (CHANNELS, RADIAL, COMBINATIONS)
        and conv_q.agh.shape == (1, RADIAL, COMBINATIONS)
        and aev.shifts_s.shape == (RADIAL,)
        and all(t.dtype == torch.float32 for t in tensors)
    )


class _BlockNetworkInput(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coord: Tensor,
        a: Tensor,
        q: Tensor | None,
        blocks: AtomBlocks,
        basis,
        w: Tensor,
        w_forward: Tensor,
        wq: Tensor,
    ):
        check_rows(blocks, (coord, (3,)), (a, (FEATURES,)), *([] if q is None else [(q, ())]))
        device = coord.device
        save = int(any(ctx.needs_input_grad[:3]))
        x, a = coord.detach().contiguous(), a.detach().contiguous()
        charges = 0 if q is None else 1
        q = a[:1, :1].reshape(-1) if q is None else q.detach().contiguous()  # not read without charges
        width = WIDTH if charges else CHARGE
        out = row_buffer(blocks, width, device)
        v = torch.empty((x.shape[0] if save else 1) * 3 * COMBINATIONS * SAVED, dtype=torch.float32, device=device)
        inputs = (as_warp(x, wp.vec3f), blocks.atoms, blocks.entries, blocks.counts, blocks.capacity)
        inputs += (a, q, w_forward, wq, *basis, charges, save, width, out, v)
        launch(_conv_forward_kernel, (blocks.counts.shape[0], THREADS), inputs, device)
        if save:
            ctx.save_for_backward(x, a, q, w, wq, v)
            ctx.blocks, ctx.basis, ctx.charges = blocks, basis, charges
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):
        x, a, q, w, wq, v = ctx.saved_tensors
        blocks, basis, charges, device = ctx.blocks, ctx.basis, ctx.charges, x.device
        rows, width = grad.shape
        grad = grad.contiguous()
        p = torch.empty(rows * 4 * SUMS, dtype=torch.float32, device=device)
        launch(_conv_adjoint_kernel, (rows, THREADS), (grad, v, w, wq, charges, width, p), device)
        grad_a = row_buffer(blocks, FEATURES, device)
        grad_q = row_buffer(blocks, 1, device) if charges else p[:1]
        grad_coord = row_buffer(blocks, 3, device)
        inputs = (as_warp(x, wp.vec3f), blocks.atoms, blocks.entries, blocks.counts, blocks.capacity)
        inputs += (a, q, p, grad, *basis, charges, width, grad_a, grad_q, as_warp(grad_coord, wp.vec3f))
        launch(_conv_backward_kernel, (blocks.counts.shape[0], THREADS), inputs, device)
        return grad_coord, grad_a, grad_q.view(-1) if charges else None, None, None, None, None, None


def block_network_input(
    coord: Tensor,
    a: Tensor,
    q: Tensor | None,
    blocks: AtomBlocks,
    basis: Tensor,
    w: Tensor,
    w_forward: Tensor,
    wq: Tensor,
) -> Tensor:
    """Input (T, 704) of the first perceptron, or with charges ``q`` (T,) the input (T, 733) of a later one.

    ``coord`` (T, 3) and ``a`` (T, 256) float32. ``basis``: eta, rc and the 16 shifts in host memory. ``w`` and ``wq``:
    the combination weights ``agh`` of the two ConvSV modules; ``w_forward`` is ``w.permute(1, 2, 0).contiguous()``. The
    result can be differentiated once with respect to ``coord``, ``a`` and ``q``."""
    eta, rc, *shifts = basis.tolist()
    return _BlockNetworkInput.apply(coord, a, q, blocks, (eta, rc, Shifts(*shifts)), w, w_forward, wq)

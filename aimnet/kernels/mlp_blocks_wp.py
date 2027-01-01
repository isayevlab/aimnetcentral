# type: ignore  # Warp kernel annotations (wp.array(dtype=...)) are not valid static types; as in conv_sv_2d_sp_wp.py

"""Perceptrons with GELU activations and the charge update between two AIMNet2 message passes (Warp).

``gelu_mlp`` is ``nn.Sequential(Linear, GELU, Linear, ...)`` for inference: PyTorch's matrix products, and one launch
per layer that adds the bias, applies the exact GELU and keeps its slope for the backward pass. Rows of padding atoms
are zero, as after ``nbops.mask_i_``::

    y = x + b        gelu(y) = y Phi(y)        gelu'(y) = Phi(y) + y phi(y)

``update_charges`` is ``AIMNet2._update_q`` with ``ops.nse`` for one charge channel. With the perceptron output
``(u, f, da)`` of every atom and the sums over its structure::

    u_i = q_i + out_i[0]        q'_i = u_i + f_i^2 (Q - sum_j u_j) / (sum_j f_j^2 + 1e-6)        a'_i = a_i + da_i

and backward, with the gradients l of q' and L of a'::

    m_i = l_i - sum_j l_j f_j^2 / (sum_j f_j^2 + 1e-6)
    dL/dq_i = dL/du_i = m_i        dL/df_i = 2 f_i m_i (Q - sum_j u_j) / (sum_j f_j^2 + 1e-6)        dL/dda_i = L_i

Neither can be differentiated twice.
"""

import torch
import warp as wp
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

from .atom_blocks_wp import (
    THREADS,
    AtomBlocks,
    FloatArray,
    FloatTable,
    IntArray,
    NumberArray,
    as_warp,
    check_rows,
    launch,
    table,
)

FEATURES = 256
UPDATE = FEATURES + 2  # columns of the perceptron output: charge, weight, features


# =============================================================================
# Warp Kernels
# =============================================================================


@wp.kernel(enable_backward=False, module="unique")
def _layer_kernel(
    x: FloatTable, bias: FloatArray, numbers: NumberArray, gelu: wp.int32, save: wp.int32, slope: FloatTable
):
    """x = gelu(x + bias), or x + bias without ``gelu``."""
    i, k = wp.tid()
    y = x[i, k] + bias[k]
    if numbers[i] == wp.int64(0):
        x[i, k] = 0.0
        if save != 0:
            slope[i, k] = 0.0
    elif gelu != 0:
        phi = 0.5 * wp.erfc(-0.7071067811865476 * y)
        x[i, k] = y * phi
        if save != 0:
            slope[i, k] = phi + 0.3989422804014327 * y * wp.exp(-0.5 * y * y)
    else:
        x[i, k] = y


@wp.kernel(enable_backward=False, module="unique")
def _charge_sums_kernel(
    out_: FloatArray,  # (T, 258)
    q: FloatArray,  # (T,)
    has_q: wp.int32,
    total_charge: FloatArray,  # (B,)
    structures: wp.array(dtype=wp.vec3i),
    per_weight: wp.array(dtype=wp.vec2f),  # (B,) (Q - sum u, 1) / (sum f^2 + 1e-6)
):
    s, t = wp.tid()
    out = table(out_, UPDATE)
    sums = wp.vec2d()
    for i in range(structures[s][0] + t, structures[s][1], THREADS):
        u = out[i, 0]
        if has_q != 0:
            u += q[i]
        f = out[i, 1]
        sums += wp.vec2d(wp.float64(u), wp.float64(f * f))
    totals = wp.tile_sum(wp.tile(sums), axis=1)
    if t == 0:
        inverse = 1.0 / (wp.float32(totals[1]) + 1.0e-6)
        per_weight[s] = wp.vec2f((total_charge[s] - wp.float32(totals[0])) * inverse, inverse)


@wp.kernel(enable_backward=False, module="unique")
def _charge_update_kernel(
    out_: FloatArray,
    a_: FloatArray,
    q: FloatArray,
    has_q: wp.int32,
    structure_of_row: IntArray,
    per_weight: wp.array(dtype=wp.vec2f),
    a_new_: FloatArray,
    q_new: FloatArray,
):
    i, k = wp.tid()
    out = table(out_, UPDATE)
    table(a_new_, FEATURES)[i, k] = table(a_, FEATURES)[i, k] + out[i, k + 2]
    if k == 0:
        u = out[i, 0]
        if has_q != 0:
            u += q[i]
        q_new[i] = u + out[i, 1] * out[i, 1] * per_weight[structure_of_row[i]][0]


@wp.kernel(enable_backward=False, module="unique")
def _charge_adjoint_sums_kernel(
    grad_q: FloatArray,
    f: FloatArray,
    structures: wp.array(dtype=wp.vec3i),
    per_weight: wp.array(dtype=wp.vec2f),
    mean: FloatArray,  # (B,) sum l f^2 / (sum f^2 + 1e-6)
):
    s, t = wp.tid()
    total = wp.float64(0.0)
    for i in range(structures[s][0] + t, structures[s][1], THREADS):
        total += wp.float64(grad_q[i] * f[i] * f[i])
    total = wp.tile_sum(wp.tile(total))[0]
    if t == 0:
        mean[s] = wp.float32(total) * per_weight[s][1]


@wp.kernel(enable_backward=False, module="unique")
def _charge_adjoint_kernel(
    grad_a_: FloatArray,
    grad_q: FloatArray,
    f: FloatArray,
    structure_of_row: IntArray,
    per_weight: wp.array(dtype=wp.vec2f),
    mean: FloatArray,
    grad_out_: FloatArray,  # (T, 258)
    grad_u: FloatArray,  # (T,)
):
    i, k = wp.tid()
    grad_out = table(grad_out_, UPDATE)
    grad_out[i, k + 2] = table(grad_a_, FEATURES)[i, k]
    if k == 0:
        s = structure_of_row[i]
        m = grad_q[i] - mean[s]
        grad_u[i] = m
        grad_out[i, 0] = m
        grad_out[i, 1] = 2.0 * f[i] * m * per_weight[s][0]


# =============================================================================
# Autograd Functions
# =============================================================================


class _GeluMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, numbers: Tensor, last_linear: bool, *parameters: Tensor):
        layers = len(parameters) // 2
        slopes = []
        for k in range(layers):
            weight, bias = parameters[2 * k], parameters[2 * k + 1]
            x = torch.mm(x, weight.t())
            gelu = not (last_linear and k == layers - 1)
            save = gelu and ctx.needs_input_grad[0]
            slope = torch.empty_like(x) if save else x
            inputs = (as_warp(x), bias, numbers, int(gelu), int(save), as_warp(slope))
            launch(_layer_kernel, tuple(x.shape), inputs, x.device, 256)
            if save:
                slopes.append(slope)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(*slopes, *parameters[::2])
            ctx.layers = layers
        return x

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):
        saved, layers = ctx.saved_tensors, ctx.layers
        slopes, weights = saved[:-layers], saved[-layers:]
        for k in reversed(range(layers)):
            if k < len(slopes):
                # The incoming gradient may be shared with other consumers; products of this loop are not.
                grad = grad * slopes[k] if k == layers - 1 else grad.mul_(slopes[k])
            grad = torch.mm(grad, weights[k])
        return grad, None, None, *([None] * (2 * layers))


class _UpdateCharges(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: Tensor, a: Tensor, q: Tensor | None, total_charge: Tensor, blocks: AtomBlocks):
        check_rows(blocks, (out, (UPDATE,)), (a, (FEATURES,)), *([] if q is None else [(q, ())]))
        if total_charge.shape != blocks.structures.shape[:1] or total_charge.dtype != torch.float32:
            raise ValueError("expected one total charge (float32) per structure")
        out, a, device, rows = out.detach().contiguous(), a.detach().contiguous(), out.device, out.shape[0]
        has_q = 0 if q is None else 1
        q = total_charge if q is None else q.detach().contiguous()  # not read without has_q
        structures = as_warp(blocks.structures, wp.vec3i)
        per_weight = torch.empty((blocks.structures.shape[0], 2), dtype=torch.float32, device=device)
        inputs = (out, q, has_q, total_charge.contiguous(), structures, as_warp(per_weight, wp.vec2f))
        launch(_charge_sums_kernel, (per_weight.shape[0], THREADS), inputs, device)
        a_new = torch.empty((rows, FEATURES), dtype=torch.float32, device=device)
        q_new = torch.empty(rows, dtype=torch.float32, device=device)
        inputs = (out, a, q, has_q, blocks.structure_of_row, as_warp(per_weight, wp.vec2f), a_new, q_new)
        launch(_charge_update_kernel, (rows, FEATURES), inputs, device, FEATURES)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(out[:, 1].clone(), per_weight)
            ctx.blocks, ctx.has_q = blocks, has_q
        return a_new, q_new

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_a: Tensor, grad_q: Tensor):
        (f, per_weight), blocks, device, rows = ctx.saved_tensors, ctx.blocks, grad_a.device, grad_a.shape[0]
        grad_a, grad_q = grad_a.contiguous(), grad_q.contiguous()
        mean = torch.empty(per_weight.shape[0], dtype=torch.float32, device=device)
        inputs = (grad_q, f, as_warp(blocks.structures, wp.vec3i), as_warp(per_weight, wp.vec2f), mean)
        launch(_charge_adjoint_sums_kernel, (mean.shape[0], THREADS), inputs, device)
        grad_out = torch.empty((rows, UPDATE), dtype=torch.float32, device=device)
        grad_u = torch.empty(rows, dtype=torch.float32, device=device)
        inputs = (grad_a, grad_q, f, blocks.structure_of_row, as_warp(per_weight, wp.vec2f), mean, grad_out, grad_u)
        launch(_charge_adjoint_kernel, (rows, FEATURES), inputs, device, FEATURES)
        return grad_out, grad_a, grad_u if ctx.has_q else None, None, None


def supports_mlp(mlp: nn.Module, *, scalar_output: bool = False) -> bool:
    """Whether ``gelu_mlp`` computes this module: float32 linear layers with bias, an exact GELU between any two."""
    if type(mlp) is not nn.Sequential or len(mlp) == 0:
        return False
    layers = list(mlp)
    if not all(
        type(m) is nn.Linear and m.bias is not None and m.weight.dtype == m.bias.dtype == torch.float32
        if k % 2 == 0
        else type(m) is nn.GELU and m.approximate == "none"
        for k, m in enumerate(layers)
    ):
        return False
    # A final GELU preserves the width of the last linear layer.
    return not scalar_output or layers[::2][-1].weight.shape[0] == 1


def gelu_mlp(mlp: nn.Sequential, x: Tensor, blocks: AtomBlocks) -> Tensor:
    """``mlp(x)`` for a module accepted by ``supports_mlp`` and ``x`` (..., n) float32, zero for padding atoms.

    Differentiable once in ``x``, whose leading dimensions are the rows of the ``blocks``."""
    parameters = [p.detach() for m in mlp if type(m) is nn.Linear for p in (m.weight, m.bias)]
    rows = x.flatten(0, -2)
    check_rows(blocks, (rows, rows.shape[1:]))
    out = _GeluMLP.apply(rows, blocks.numbers, len(mlp) % 2 == 1, *parameters)
    return out.view(*x.shape[:-1], -1)


def update_charges(
    out: Tensor, a: Tensor, q: Tensor | None, total_charge: Tensor, blocks: AtomBlocks
) -> tuple[Tensor, Tensor]:
    """New features (T, 256) and charges (T,) from the perceptron output ``out`` (T, 258), whose dummy rows are zero.

    ``q``: charges of the previous pass, None after the first one. ``total_charge`` (B,)."""
    return _UpdateCharges.apply(out, a, q, total_charge, blocks)

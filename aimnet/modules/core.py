from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor, nn

from aimnet import constants, nbops, ops
from aimnet.config import get_init_module, get_module


def MLP(
    n_in: int,
    n_out: int,
    hidden: list[int] | None = None,
    activation_fn: Callable | str = "torch.nn.GELU",
    activation_kwargs: dict[str, Any] | None = None,
    weight_init_fn: Callable | str = "torch.nn.init.xavier_normal_",
    bias: bool = True,
    last_linear: bool = True,
):
    """Convenience function to build MLP from config"""
    if hidden is None:
        hidden = []
    if activation_kwargs is None:
        activation_kwargs = {}
    # hp search hack
    hidden = [x for x in hidden if x > 0]
    if isinstance(activation_fn, str):
        activation_fn = get_init_module(activation_fn, kwargs=activation_kwargs, role="activation")
    activation = cast(nn.Module, activation_fn)
    if isinstance(weight_init_fn, str):
        weight_init_fn = get_module(weight_init_fn, role="initializer")
    weight_init = cast(Callable[[Tensor], Any], weight_init_fn)
    sizes = [n_in, *hidden, n_out]
    layers: list[nn.Module] = []
    for i in range(1, len(sizes)):
        n_in, n_out = sizes[i - 1], sizes[i]
        layer = nn.Linear(n_in, n_out, bias=bias)
        with torch.no_grad():
            weight_init(layer.weight)
            if bias:
                nn.init.zeros_(layer.bias)
        layers.append(layer)
        if not (last_linear and i == len(sizes) - 1):
            layers.append(activation)
    return nn.Sequential(*layers)


class Embedding(nn.Embedding):
    def __init__(self, init: dict[int, Any] | None = None, **kwargs):
        super().__init__(**kwargs)
        with torch.no_grad():
            if init is not None:
                for i in range(self.weight.shape[0]):
                    if self.padding_idx is not None and i == self.padding_idx:
                        continue
                    if i in init:
                        self.weight[i] = init[i]
                    else:
                        self.weight[i].fill_(float("nan"))
                for k, v in init.items():
                    self.weight[k] = v

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.weight)
        if self.padding_idx is not None:
            with torch.no_grad():
                self.weight[self.padding_idx].fill_(0)


class AtomicShift(nn.Module):
    def __init__(
        self,
        key_in: str,
        key_out: str,
        num_types: int = 64,
        dtype: torch.dtype = torch.float,
        requires_grad: bool = True,
        reduce_sum=False,
    ):
        super().__init__()
        shifts = nn.Embedding(num_types, 1, padding_idx=0, dtype=dtype)
        shifts.weight.requires_grad_(requires_grad)
        self.shifts = shifts
        self.key_in = key_in
        self.key_out = key_out
        self.reduce_sum = reduce_sum

    def extra_repr(self) -> str:
        return f"key_in: {self.key_in}, key_out: {self.key_out}"

    def forward(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        shifts = self.shifts(data["numbers"]).squeeze(-1)
        if self.reduce_sum:
            shifts = nbops.mol_sum(shifts, data)
        data[self.key_out] = data[self.key_in] + shifts
        return data


class AtomicSum(nn.Module):
    def __init__(self, key_in: str, key_out: str):
        super().__init__()
        self.key_in = key_in
        self.key_out = key_out

    def extra_repr(self) -> str:
        return f"key_in: {self.key_in}, key_out: {self.key_out}"

    def forward(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        if "_atom_blocks" in data:  # validated by the calculator (inference_kernels=True)
            from aimnet.kernels.atom_blocks_wp import structure_sums  # type: ignore[attr-defined]

            data[self.key_out] = structure_sums(data[self.key_in].flatten(), data["_atom_blocks"])
            return data
        data[self.key_out] = nbops.mol_sum(data[self.key_in], data)
        return data


class Output(nn.Module):
    def __init__(self, mlp: dict | nn.Module, n_in: int, n_out: int, key_in: str, key_out: str):
        super().__init__()
        self.key_in = key_in
        self.key_out = key_out
        if isinstance(mlp, nn.Module):
            self.mlp = mlp
        else:
            self.mlp = MLP(n_in=n_in, n_out=n_out, **mlp)

    def extra_repr(self) -> str:
        return f"key_in: {self.key_in}, key_out: {self.key_out}"

    def forward(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        if "_atom_blocks" in data:  # validated by the calculator (inference_kernels=True)
            from aimnet.kernels.mlp_blocks_wp import gelu_mlp  # type: ignore[attr-defined]

            data[self.key_out] = gelu_mlp(self.mlp, data[self.key_in], data["_atom_blocks"]).squeeze(-1)
            return data
        v = self.mlp(data[self.key_in]).squeeze(-1)
        if nbops.is_input_padded(data):
            v = nbops.mask_i_(v, data, mask_value=0.0)
        data[self.key_out] = v
        return data


class Forces(nn.Module):
    def __init__(self, module: nn.Module, x: str = "coord", y: str = "energy", key_out: str = "forces"):
        super().__init__()
        self.module = module
        self.x = x
        self.y = y
        self.key_out = key_out

    def forward(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        prev = torch.is_grad_enabled()
        torch.set_grad_enabled(True)
        data[self.x].requires_grad_(True)
        data = self.module(data)
        y = data[self.y]
        g = torch.autograd.grad([y.sum()], [data[self.x]], create_graph=self.training)[0]
        assert g is not None
        data[self.key_out] = -g
        torch.set_grad_enabled(prev)
        return data


class Dipole(nn.Module):
    def __init__(self, key_in: str = "charges", key_out: str = "dipole", center_coord: bool = False):
        super().__init__()
        self.center_coord = center_coord
        self.key_out = key_out
        self.key_in = key_in
        self.mass: Tensor
        self.register_buffer("mass", constants.get_masses())

    def extra_repr(self) -> str:
        return f"key_in: {self.key_in}, key_out: {self.key_out}, center_coord: {self.center_coord}"

    def forward(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        q = data[self.key_in]
        r = data["coord"]
        if self.center_coord:
            r = ops.center_coordinates(r, data, self.mass[data["numbers"]])
        data[self.key_out] = nbops.mol_sum(q.unsqueeze(-1) * r, data)
        return data


class Quadrupole(Dipole):
    def __init__(self, key_in: str = "charges", key_out: str = "quadrupole", center_coord: bool = False):
        super().__init__(key_in=key_in, key_out=key_out, center_coord=center_coord)

    def forward(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        q = data[self.key_in]
        r = data["coord"]
        if self.center_coord:
            r = ops.center_coordinates(r, data, self.mass[data["numbers"]])
        _x = torch.cat([r.pow(2), r * r.roll(-1, -1)], dim=-1)
        quad = nbops.mol_sum(q.unsqueeze(-1) * _x, data)
        _x1, _x2 = quad.split(3, dim=-1)
        _x1 = _x1 - _x1.mean(dim=-1, keepdim=True)
        quad = torch.cat([_x1, _x2], dim=-1)
        data[self.key_out] = quad
        return data


class SRRep(nn.Module):
    """GFN1-style short-range pair repulsion.

    Adds ``sum_j exp(-alpha_ij * r_ij**1.5) * Zeff_ij / r_ij`` over the listed
    neighbors of each atom, with the GFN1-xTB element parameters.

    Parameters
    ----------
    key_out : str
        Key the repulsion energy is written to. It is added to an existing
        value, so use the model's energy key (for example ``"energy"``) to
        include the term in the total energy. The default ``"e_rep"`` keeps it
        separate.
    cutoff_fn : str
        Switching function applied to each pair: ``"none"`` (no switching),
        ``"exp_cutoff"`` or ``"cosine_cutoff"``. Any other value raises
        ``ValueError``.
    rc : float
        Cutoff radius in Angstrom used by the switching function.
    reduce_sum : bool
        If True, sum the per-atom energies over each molecule. Place the
        module after the atomic sum in that case, so the molecular total is
        not added to every atom.
    """

    _CUTOFF_FNS = ("none", "exp_cutoff", "cosine_cutoff")

    def __init__(self, key_out="e_rep", cutoff_fn="none", rc=5.2, reduce_sum=True):
        super().__init__()
        from aimnet.constants import get_gfn1_rep

        if cutoff_fn not in self._CUTOFF_FNS:
            raise ValueError(f"Unknown cutoff_fn {cutoff_fn!r} for SRRep; expected one of {self._CUTOFF_FNS}.")
        self.key_out = key_out
        self.cutoff_fn = cutoff_fn
        self.reduce_sum = reduce_sum

        self.rc: Tensor
        self.register_buffer("rc", torch.tensor(rc))
        gfn1_repa, gfn1_repb = get_gfn1_rep()
        weight = torch.stack([gfn1_repa, gfn1_repb], dim=-1)
        self.params = nn.Embedding(87, 2, padding_idx=0, _weight=weight)
        self.params.weight.requires_grad_(False)

    def forward(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        p = self.params(data["numbers"])
        p_i, p_j = nbops.get_ij(p, data)
        p_ij = p_i * p_j
        alpha_ij, zeff_ij = p_ij.unbind(-1)
        d_ij = data["d_ij"]
        e = torch.exp(-alpha_ij * d_ij.pow(1.5)) * zeff_ij / d_ij
        e = nbops.mask_ij_(e, data, 0.0)
        if self.cutoff_fn == "exp_cutoff":
            e = e * ops.exp_cutoff(d_ij, self.rc)
        elif self.cutoff_fn == "cosine_cutoff":
            e = e * ops.cosine_cutoff(d_ij, self.rc)
        e = e.sum(-1)
        if self.reduce_sum:
            e = nbops.mol_sum(e, data)
        if self.key_out in data:
            data[self.key_out] = data[self.key_out] + e
        else:
            data[self.key_out] = e
        return data

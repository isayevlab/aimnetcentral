"""Regression tests for embedded tabulated DFT-D3 Hessian and stress (issue #132).

Verifies that a tabulated ``DFTD3`` module inside a model's own module tree
produces correct second derivatives (Hessian) and cell gradients (stress)
through the differentiable ``_compute_energy_torch`` path, now activated
automatically via the ``_dftd3_differentiable`` data-dict signal.
"""

import pytest
import torch
from conftest import add_dftd3_keys

from aimnet import nbops
from aimnet.modules.lr import DFTD3


def _diff_marker(device) -> torch.Tensor:
    """Empty bool Tensor marker matching derivatives.set_grad_tensors."""
    return torch.empty(0, dtype=torch.bool, device=device)


def _standalone_dftd3_energy(module, data):
    """Differentiable DFTD3 energy via the torch path (ground truth)."""
    return module._compute_energy_torch(data).sum()


def _fd_hessian(energy_fn, coord_flat, step=5e-3):
    """Central finite-difference Hessian."""
    coord0 = coord_flat.detach().clone()
    ndim = coord0.numel()
    hessian = torch.empty(ndim, ndim, dtype=coord0.dtype, device=coord0.device)
    eye = torch.eye(ndim, dtype=coord0.dtype, device=coord0.device)
    energy0 = energy_fn(coord0)
    for i in range(ndim):
        e_i = eye[i]
        e_plus = energy_fn(coord0 + step * e_i)
        e_minus = energy_fn(coord0 - step * e_i)
        hessian[i, i] = (e_plus - 2.0 * energy0 + e_minus) / (step * step)
        for j in range(i + 1, ndim):
            e_j = eye[j]
            e_pp = energy_fn(coord0 + step * e_i + step * e_j)
            e_pm = energy_fn(coord0 + step * e_i - step * e_j)
            e_mp = energy_fn(coord0 - step * e_i + step * e_j)
            e_mm = energy_fn(coord0 - step * e_i - step * e_j)
            value = (e_pp - e_pm - e_mp + e_mm) / (4.0 * step * step)
            hessian[i, j] = value
            hessian[j, i] = value
    return hessian


# ---------------------------------------------------------------------------
# Hessian tests (non-periodic)
# ---------------------------------------------------------------------------


class TestEmbeddedDFTD3Hessian:
    """Embedded tabulated DFTD3 Hessian through the differentiable path."""

    def test_differentiable_flag_activates_torch_path(self, device):
        """The ``_dftd3_differentiable`` data-dict flag switches to the torch path."""
        module = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=8.0).to(device=device, dtype=torch.float64)

        coord0 = torch.tensor([[[0.0, 0.0, 0.0], [1.65, 0.10, 0.0]]], dtype=torch.float64, device=device)
        numbers = torch.tensor([[6, 8]], device=device)

        template = {"coord": coord0, "numbers": numbers}
        template = add_dftd3_keys(template, device, cutoff=8.0)
        template = nbops.set_nb_mode(template)
        template = nbops.calc_masks(template)

        # Without flag: uses _DFTD3EnergyFunction (first-order only).
        # The custom backward produces a gradient but no graph — grad_fn is None,
        # so second derivatives are structurally unavailable (the core bug).
        coord_nf = coord0.detach().clone().requires_grad_(True)
        out_no_flag = module({**template, "coord": coord_nf})
        grad_no_flag = torch.autograd.grad(out_no_flag["energy"].sum(), coord_nf, create_graph=True)[0]
        assert grad_no_flag.grad_fn is None, "Without flag, grad should have no graph"

        # With flag: uses _compute_energy_torch (fully differentiable)
        coord_wf = coord0.detach().clone().requires_grad_(True)
        out_flag = module({**template, "coord": coord_wf, "_dftd3_differentiable": _diff_marker(device)})
        grad_flag = torch.autograd.grad(out_flag["energy"].sum(), coord_wf, create_graph=True)[0]
        assert grad_flag.grad_fn is not None, "With flag, grad should retain a graph"
        second_flag = torch.autograd.grad(grad_flag.pow(2).sum(), coord_wf)[0]
        assert second_flag is not None
        assert second_flag.abs().sum() > 0

    def test_embedded_hessian_matches_finite_difference(self, device):
        """Embedded DFTD3 Hessian (via _dftd3_differentiable) matches central FD."""
        module = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=8.0).to(device=device, dtype=torch.float64)

        coord0 = torch.tensor([[0.0, 0.0, 0.0], [1.65, 0.10, 0.0]], dtype=torch.float64, device=device)
        numbers = torch.tensor([[6, 8]], device=device)
        template = {"coord": coord0.unsqueeze(0), "numbers": numbers}
        template = add_dftd3_keys(template, device, cutoff=8.0)
        template = nbops.set_nb_mode(template)
        template = nbops.calc_masks(template)

        def energy_fn(coord_flat):
            data = {**template, "coord": coord_flat.reshape(1, 2, 3), "_dftd3_differentiable": _diff_marker(device)}
            return module(data)["energy"].sum()

        coord_flat = coord0.reshape(-1).requires_grad_(True)
        h_auto = torch.autograd.functional.hessian(energy_fn, coord_flat.detach())
        h_fd = _fd_hessian(lambda c: energy_fn(c).detach(), coord_flat.detach())

        torch.testing.assert_close(h_auto, h_fd, rtol=5e-3, atol=5e-3)

    def test_embedded_hessian_matches_external_hessian_path(self, device):
        """Embedded (flag) path gives the same Hessian as the external hessian=True path."""
        module = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=8.0).to(device=device, dtype=torch.float64)

        coord0 = torch.tensor(
            [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            dtype=torch.float64,
            device=device,
        )
        numbers = torch.tensor([[8, 1, 1]], device=device)
        template = {"coord": coord0.unsqueeze(0), "numbers": numbers}
        template = add_dftd3_keys(template, device, cutoff=8.0)
        template = nbops.set_nb_mode(template)
        template = nbops.calc_masks(template)

        # External hessian=True path (ground truth)
        def energy_ext(coord_flat):
            data = {**template, "coord": coord_flat.reshape(1, 3, 3)}
            return _standalone_dftd3_energy(module, data)

        h_ext = torch.autograd.functional.hessian(energy_ext, coord0.reshape(-1))

        # Embedded path with _dftd3_differentiable flag
        def energy_embedded(coord_flat):
            data = {**template, "coord": coord_flat.reshape(1, 3, 3), "_dftd3_differentiable": _diff_marker(device)}
            return module(data)["energy"].sum()

        h_embedded = torch.autograd.functional.hessian(energy_embedded, coord0.reshape(-1))

        torch.testing.assert_close(h_embedded, h_ext, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# PBC stress / cell-gradient tests
# ---------------------------------------------------------------------------


def _setup_pbc_data(coord_real, cell_value, numbers_real, device, cutoff=8.0):
    """Build flat nb_mode=1 PBC data with a real neighbor list."""
    from nvalchemiops.torch.neighbors import neighbor_list

    n_real = coord_real.shape[0]
    pad_idx = n_real
    pbc = torch.tensor([True, True, True], device=device)
    batch_idx_real = torch.zeros(n_real, dtype=torch.int32, device=device)

    max_neighbors = 512
    nbmat_real, num_neighbors, shifts_real = neighbor_list(
        positions=coord_real,
        cutoff=cutoff,
        cell=cell_value.unsqueeze(0),
        pbc=pbc,
        batch_idx=batch_idx_real,
        max_neighbors=max_neighbors,
        half_fill=False,
        fill_value=pad_idx,
    )
    assert int(num_neighbors.max().item()) <= max_neighbors, (
        f"Neighbor list overflowed max_neighbors={max_neighbors} (max count {int(num_neighbors.max().item())})"
    )

    coord = torch.cat([coord_real, coord_real.new_zeros((1, 3))], dim=0)
    numbers = torch.cat([numbers_real, numbers_real.new_zeros((1,))], dim=0)
    mol_idx = torch.zeros(coord.shape[0], dtype=torch.long, device=device)

    actual_max = int(nbmat_real.shape[1])
    nbmat = torch.full((n_real + 1, actual_max), pad_idx, dtype=torch.long, device=device)
    nbmat[:n_real] = nbmat_real
    shifts = torch.zeros((n_real + 1, actual_max, 3), dtype=torch.int32, device=device)
    shifts[:n_real] = shifts_real.to(torch.int32)

    data = {
        "coord": coord,
        "numbers": numbers,
        "cell": cell_value,
        "mol_idx": mol_idx,
        "nbmat": nbmat,
        "shifts": shifts,
        "nbmat_dftd3": nbmat,
        "shifts_dftd3": shifts,
        "cutoff_dftd3": torch.tensor(float(cutoff), device=device),
    }
    data = nbops.set_nb_mode(data)
    data = nbops.calc_masks(data)
    return data


class TestEmbeddedDFTD3Stress:
    """Embedded tabulated DFTD3 cell gradient / stress through the differentiable path."""

    def test_embedded_cell_grad_nonzero(self, pbc_crystal_small, device):
        """The ``_dftd3_differentiable`` flag produces a non-zero cell gradient."""
        coord_real = pbc_crystal_small["coord"].to(device=device, dtype=torch.float64)
        cell0 = pbc_crystal_small["cell"].to(device=device, dtype=torch.float64)
        numbers_real = pbc_crystal_small["numbers"].to(device)
        module = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=8.0).to(device=device, dtype=torch.float64)

        template = _setup_pbc_data(coord_real, cell0, numbers_real, device)

        # Simulate the calculator's stress setup: coord @ scaling, cell @ scaling
        coord_unstrained = template["coord"].detach().clone().requires_grad_(True)
        scaling = torch.eye(3, device=device, dtype=torch.float64, requires_grad=True)
        data = {
            **template,
            "coord": coord_unstrained @ scaling,
            "cell": cell0 @ scaling,
            "_dftd3_differentiable": _diff_marker(device),
        }

        out = module(data)
        grad_scaling = torch.autograd.grad(out["energy"].sum(), scaling)[0]

        assert grad_scaling is not None
        assert grad_scaling.abs().sum() > 0, "Cell gradient is zero — differentiable path not active"

    @pytest.mark.slow
    def test_embedded_strain_grad_matches_fd(self, pbc_crystal_small, device):
        """Embedded strain gradient (via _dftd3_differentiable) matches FD."""
        coord_real = pbc_crystal_small["coord"].to(device=device, dtype=torch.float64)
        cell0 = pbc_crystal_small["cell"].to(device=device, dtype=torch.float64)
        numbers_real = pbc_crystal_small["numbers"].to(device)
        module = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=8.0).to(device=device, dtype=torch.float64)

        template = _setup_pbc_data(coord_real, cell0, numbers_real, device)

        def energy_at_scaling(scaling_value):
            coord_s = template["coord"].detach() @ scaling_value
            cell_s = cell0 @ scaling_value
            data = {**template, "coord": coord_s, "cell": cell_s, "_dftd3_differentiable": _diff_marker(device)}
            return module(data)["energy"].sum()

        # Autograd strain gradient
        scaling = torch.eye(3, device=device, dtype=torch.float64, requires_grad=True)
        e_auto = energy_at_scaling(scaling)
        grad_auto = torch.autograd.grad(e_auto, scaling)[0]

        # FD strain gradient
        delta = 1e-3
        identity = torch.eye(3, device=device, dtype=torch.float64)
        fd_grad = torch.zeros(3, 3, device=device, dtype=torch.float64)
        for i in range(3):
            for j in range(3):
                s_p = identity.clone()
                s_p[i, j] += delta
                s_m = identity.clone()
                s_m[i, j] -= delta
                fd_grad[i, j] = (energy_at_scaling(s_p).item() - energy_at_scaling(s_m).item()) / (2 * delta)

        torch.testing.assert_close(grad_auto, fd_grad, rtol=5e-3, atol=5e-3)

    def test_embedded_strain_grad_matches_external_virial(self, pbc_crystal_small, device):
        """Embedded (flag) strain gradient agrees with the external virial terms."""
        coord_real = pbc_crystal_small["coord"].to(device=device, dtype=torch.float64)
        cell0 = pbc_crystal_small["cell"].to(device=device, dtype=torch.float64)
        numbers_real = pbc_crystal_small["numbers"].to(device)
        module = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=8.0).to(device=device, dtype=torch.float64)

        template = _setup_pbc_data(coord_real, cell0, numbers_real, device)

        # External path: explicit virial terms
        _, terms = module(dict(template), compute_forces=True, compute_virial=True)
        assert terms is not None and terms.virial is not None
        external_virial = terms.virial.detach()
        if external_virial.ndim == 3:
            external_virial = external_virial.sum(dim=0)

        # Embedded path: strain autograd with _dftd3_differentiable flag
        coord_unstrained = template["coord"].detach().clone().requires_grad_(True)
        scaling = torch.eye(3, device=device, dtype=torch.float64, requires_grad=True)
        data = {
            **template,
            "coord": coord_unstrained @ scaling,
            "cell": cell0 @ scaling,
            "_dftd3_differentiable": _diff_marker(device),
        }
        out = module(data)
        _grad_coord, grad_scaling = torch.autograd.grad(out["energy"].sum(), (coord_unstrained, scaling))

        # External convention: -terms.virial.mT == dE/dscaling
        torch.testing.assert_close(grad_scaling, (-external_virial.mT).double(), rtol=1e-4, atol=1e-4)

    @pytest.mark.slow
    def test_embedded_pbc_hessian_matches_fd(self, pbc_crystal_small, device):
        """PBC Hessian (force→Hessian FD) through embedded (flag) path matches FD."""
        coord_real = pbc_crystal_small["coord"].to(device=device, dtype=torch.float64)
        cell0 = pbc_crystal_small["cell"].to(device=device, dtype=torch.float64)
        numbers_real = pbc_crystal_small["numbers"].to(device)
        module = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=8.0).to(device=device, dtype=torch.float64)

        template = _setup_pbc_data(coord_real, cell0, numbers_real, device)

        def force_at_coord(coord_base):
            c = coord_base.detach().clone().requires_grad_(True)
            data = {**template, "coord": c, "_dftd3_differentiable": _diff_marker(device)}
            out = module(data)
            (grad,) = torch.autograd.grad(out["energy"].sum(), c)
            return -grad.detach()

        # Autograd Hessian row for a spot-check atom/component
        atom_idx, comp_idx = 3, 1
        coord0 = template["coord"].detach().clone().requires_grad_(True)
        data = {**template, "coord": coord0, "_dftd3_differentiable": _diff_marker(device)}
        out = module(data)
        forces_auto = -torch.autograd.grad(out["energy"].sum(), coord0, create_graph=True)[0]

        unit = torch.zeros_like(coord0)
        unit[atom_idx, comp_idx] = 1.0
        hessian_row = -torch.autograd.grad(forces_auto, coord0, grad_outputs=unit, retain_graph=True)[0]

        # FD Hessian row: (force(x+h*e) - force(x-h*e)) / (2h)
        delta = 5e-4
        coord_p = coord0.detach().clone()
        coord_m = coord0.detach().clone()
        coord_p[atom_idx, comp_idx] += delta
        coord_m[atom_idx, comp_idx] -= delta
        fd_hessian_row = -(force_at_coord(coord_p) - force_at_coord(coord_m)) / (2 * delta)

        torch.testing.assert_close(
            hessian_row[:-1],
            fd_hessian_row[:-1],
            rtol=1e-4,
            atol=1e-4,
        )

    def test_embedded_pbc_cell_only_grad(self, pbc_crystal_small, device):
        """cell.requires_grad=True with coord.requires_grad=False works cleanly."""
        coord_real = pbc_crystal_small["coord"].to(device=device, dtype=torch.float64)
        cell0 = pbc_crystal_small["cell"].to(device=device, dtype=torch.float64)
        numbers_real = pbc_crystal_small["numbers"].to(device)
        module = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=8.0).to(device=device, dtype=torch.float64)

        template = _setup_pbc_data(coord_real, cell0, numbers_real, device)

        coord_detached = template["coord"].detach()
        cell_leaf = cell0.detach().clone().requires_grad_(True)
        data = {
            **template,
            "coord": coord_detached,
            "cell": cell_leaf,
            "_dftd3_differentiable": _diff_marker(device),
        }
        assert not data["coord"].requires_grad
        assert data["cell"].requires_grad
        out = module(data)
        grad_cell = torch.autograd.grad(out["energy"].sum(), cell_leaf)[0]

        assert grad_cell is not None
        assert torch.isfinite(grad_cell).all()
        assert grad_cell.abs().sum() > 0

    def test_dense_mode_respects_cutoff_without_smoothing(self, device):
        """Dense nb_mode=0 torch path masks pairs at/beyond cutoff in both CN and energy."""
        module = DFTD3(
            s8=0.3908,
            a1=0.5660,
            a2=3.1280,
            cutoff=2.5,
            smoothing_fraction=0.0,
        ).to(device=device, dtype=torch.float64)

        for dist in (2.5, 3.0):
            coord = torch.tensor([[[0.0, 0.0, 0.0], [dist, 0.0, 0.0]]], dtype=torch.float64, device=device)
            numbers = torch.tensor([[6, 8]], device=device)
            data = {"coord": coord, "numbers": numbers}
            data = nbops.set_nb_mode(data)
            data = nbops.calc_masks(data)

            e_kernel = module(dict(data))["energy"]
            e_torch = module({**data, "_dftd3_differentiable": _diff_marker(device)})["energy"]

            torch.testing.assert_close(e_torch, e_kernel, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(e_torch, torch.zeros_like(e_torch), rtol=1e-12, atol=1e-12)


def _make_embedded_dftd3_calc(device, *, deterministic: bool = False, train: bool = False, cutoff: float = 8.0):
    """Build a minimal AIMNet2Calculator wrapping an embedded tabulated DFTD3."""
    from aimnet.calculators import AIMNet2Calculator

    dispersion = DFTD3(s8=0.3908, a1=0.5660, a2=3.1280, cutoff=cutoff)

    class _EmbeddedDFTD3Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cutoff = 5.0
            self.outputs = torch.nn.ModuleDict({"d3bj": dispersion})
            self._metadata = {
                "cutoff": 5.0,
                "needs_coulomb": False,
                "needs_dispersion": False,
                "has_embedded_lr": True,
                "has_embedded_d3ts": False,
                "implemented_species": [1, 6, 7, 8],
            }

        def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            data = nbops.set_nb_mode(data)
            data = nbops.calc_masks(data)
            return self.outputs["d3bj"](data)

    AIMNet2Calculator._constructed_families.clear()
    calc = AIMNet2Calculator(_EmbeddedDFTD3Model(), device=device, deterministic=deterministic, train=train)
    return calc, dispersion


class TestEmbeddedDFTD3CalculatorIntegration:
    """Calculator-level routing for embedded tabulated DFTD3."""

    def test_train_forces_fast_path_skips_torch_path(self, device, monkeypatch):
        """train=True with forces=True keeps the fast kernel path (no _compute_energy_torch)."""
        calc, dispersion = _make_embedded_dftd3_calc(device, train=True)
        calls = 0
        orig = dispersion._compute_energy_torch

        def _spy(data):
            nonlocal calls
            calls += 1
            return orig(data)

        monkeypatch.setattr(dispersion, "_compute_energy_torch", _spy)
        data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [1.65, 0.10, 0.0], [-0.24, 1.45, 0.20]], device=device),
            "numbers": torch.tensor([6, 8, 1], device=device),
            "charge": 0.0,
        }
        res_train = calc.eval(dict(data), forces=True)
        assert calls == 0, "train=True, forces=True should not enter _compute_energy_torch"
        assert torch.isfinite(res_train["forces"]).all()
        assert res_train["forces"].abs().sum() > 0

        res_hess = calc.eval(dict(data), hessian=True)
        assert calls == 1
        torch.testing.assert_close(res_train["forces"].detach(), res_hess["forces"].detach(), rtol=1e-4, atol=1e-4)

    def test_caller_owned_coord_and_cell_requires_grad(self, device):
        """Caller-attached coord/cell autograd graphs activate the differentiable path."""
        calc, _ = _make_embedded_dftd3_calc(device)
        calc_train, _ = _make_embedded_dftd3_calc(device, train=True)

        # 1. External Hessian over calc.eval(data) with coord.requires_grad=True
        coord0 = torch.tensor([[0.0, 0.0, 0.0], [1.65, 0.10, 0.0], [-0.24, 1.45, 0.20]], device=device)
        numbers = torch.tensor([6, 8, 1], device=device)

        def energy_fn(c):
            return calc.eval({"coord": c, "numbers": numbers, "charge": 0.0})["energy"].sum()

        h_external = torch.autograd.functional.hessian(energy_fn, coord0)
        h_calc = calc.eval({"coord": coord0, "numbers": numbers, "charge": 0.0}, hessian=True)["hessian"]
        assert torch.isfinite(h_external).all()
        assert h_external.abs().sum() > 0
        torch.testing.assert_close(h_external, h_calc, rtol=1e-4, atol=1e-4)

        # 2. Caller-owned cell.requires_grad=True (forces=False on eval, and forces=True with train=True)
        pbc_coord = torch.tensor([[0.0, 0.0, 0.0], [1.65, 0.10, 0.0], [2.50, 2.50, 2.50]], device=device)
        pbc_numbers = torch.tensor([6, 8, 6], device=device)
        cell0 = torch.eye(3, device=device) * 5.0

        delta = 1e-3
        fd_grad_cell = torch.zeros_like(cell0)
        for i in range(3):
            for j in range(3):
                c_p = cell0.clone()
                c_p[i, j] += delta
                c_m = cell0.clone()
                c_m[i, j] -= delta
                e_p = calc.eval({"coord": pbc_coord, "numbers": pbc_numbers, "charge": 0.0, "cell": c_p})["energy"]
                e_m = calc.eval({"coord": pbc_coord, "numbers": pbc_numbers, "charge": 0.0, "cell": c_m})["energy"]
                fd_grad_cell[i, j] = (e_p.item() - e_m.item()) / (2 * delta)

        for active_calc, forces_flag in ((calc, False), (calc_train, True)):
            cell_leaf = cell0.clone().requires_grad_(True)
            out = active_calc.eval(
                {"coord": pbc_coord, "numbers": pbc_numbers, "charge": 0.0, "cell": cell_leaf},
                forces=forces_flag,
            )
            (grad_cell,) = torch.autograd.grad(out["energy"].sum(), cell_leaf)
            assert torch.isfinite(grad_cell).all()
            assert grad_cell.abs().sum() > 0
            torch.testing.assert_close(grad_cell, fd_grad_cell, rtol=2e-2, atol=1e-3)

    def test_deterministic_mode_routes_embedded_dftd3_through_torch_path(self, device, monkeypatch):
        """deterministic=True routes embedded DFTD3 through the pure-torch fixed-order path."""
        calc, dispersion = _make_embedded_dftd3_calc(device, deterministic=True)
        calls = 0
        orig = dispersion._compute_energy_torch

        def _spy(data):
            nonlocal calls
            calls += 1
            return orig(data)

        monkeypatch.setattr(dispersion, "_compute_energy_torch", _spy)
        mol_data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [1.65, 0.10, 0.0], [-0.24, 1.45, 0.20]], device=device),
            "numbers": torch.tensor([6, 8, 1], device=device),
            "charge": 0.0,
        }
        pbc_data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [1.65, 0.10, 0.0], [2.50, 2.50, 2.50]], device=device),
            "numbers": torch.tensor([6, 8, 6], device=device),
            "charge": 0.0,
            "cell": torch.eye(3, device=device) * 5.0,
        }

        e1 = calc.eval(dict(mol_data))
        e2 = calc.eval(dict(mol_data))
        assert calls == 2
        assert torch.equal(e1["energy"], e2["energy"])

        f1 = calc.eval(dict(mol_data), forces=True)
        f2 = calc.eval(dict(mol_data), forces=True)
        assert calls == 4
        assert torch.equal(f1["energy"], f2["energy"])
        assert torch.equal(f1["forces"], f2["forces"])

        s1 = calc.eval(dict(pbc_data), forces=True, stress=True)
        s2 = calc.eval(dict(pbc_data), forces=True, stress=True)
        assert calls == 6
        assert torch.equal(s1["energy"], s2["energy"])
        assert torch.equal(s1["forces"], s2["forces"])
        assert torch.equal(s1["stress"], s2["stress"])

        h1 = calc.eval(dict(mol_data), hessian=True)
        assert calls == 7
        assert torch.isfinite(h1["hessian"]).all()
        assert h1["hessian"].abs().sum() > 0

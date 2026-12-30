"""Tests for aimnet.nbops - neighbor operations module."""

import os
import warnings

import pytest
import torch

from aimnet import nbops


class TestSetNbMode:
    """Tests for set_nb_mode and get_nb_mode functions."""

    def test_nb_mode_0_no_nbmat(self, device):
        """Test nb_mode=0 when no neighbor matrix is provided."""
        data = {"numbers": torch.tensor([[6, 1, 1]], device=device)}
        data = nbops.set_nb_mode(data)
        assert nbops.get_nb_mode(data) == 0
        assert data["_nb_mode"].item() == 0

    def test_nb_mode_1_2d_nbmat(self, device):
        """Test nb_mode=1 when 2D neighbor matrix is provided."""
        N = 5
        nbmat = torch.randint(0, N, (N, 3), device=device)
        data = {"nbmat": nbmat}
        data = nbops.set_nb_mode(data)
        assert nbops.get_nb_mode(data) == 1
        assert data["_nb_mode"].item() == 1

    def test_nb_mode_2_3d_nbmat(self, device):
        """Test nb_mode=2 when 3D neighbor matrix is provided."""
        B, N = 2, 5
        nbmat = torch.randint(0, N, (B, N, 3), device=device)
        data = {"nbmat": nbmat}
        data = nbops.set_nb_mode(data)
        assert nbops.get_nb_mode(data) == 2
        assert data["_nb_mode"].item() == 2

    def test_invalid_nbmat_shape(self, device):
        """Test that invalid nbmat shape raises ValueError."""
        nbmat = torch.randint(0, 5, (2, 3, 4, 5), device=device)  # 4D tensor
        data = {"nbmat": nbmat}
        with pytest.raises(ValueError, match="Invalid neighbor matrix shape"):
            nbops.set_nb_mode(data)


class TestCalcMasks:
    """Tests for calc_masks function."""

    def test_calc_masks_mode_0_no_padding(self, simple_molecule):
        """Test mask calculation for mode 0 without padding."""
        data = simple_molecule.copy()
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        # Check mask shapes
        assert data["mask_i"].shape == data["numbers"].shape
        assert data["mask_ij"].shape == (1, 3, 3)  # (B, N, N)

        # No padding means mask_i should be all False
        assert not data["mask_i"].any()
        assert data["_input_padded"].item() is False

        # Diagonal should be True in mask_ij
        assert data["mask_ij"][0].diagonal().all()

    def test_calc_masks_mode_0_with_padding(self, padded_batch):
        """Test mask calculation for mode 0 with padding."""
        data = padded_batch.copy()
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        # Second molecule has padding (atom with number=0)
        assert data["mask_i"][1, 2].item() is True  # padding atom
        assert data["_input_padded"].item() is True

        # mol_sizes should be correct
        assert data["mol_sizes"][0].item() == 3  # H2O
        assert data["mol_sizes"][1].item() == 2  # H2

    def test_calc_masks_mode_1(self, device):
        """Test mask calculation for mode 1 (flat format with mol_idx)."""
        # Create flat format data
        N = 5  # 4 real atoms + 1 padding
        coord = torch.rand((N, 3), device=device)
        numbers = torch.tensor([6, 1, 1, 1, 0], device=device)  # last is padding
        mol_idx = torch.tensor([0, 0, 1, 1, 2], device=device)  # 2 molecules + padding
        nbmat = torch.tensor(
            [
                [1, 4, 4],  # neighbors of atom 0
                [0, 4, 4],  # neighbors of atom 1
                [3, 4, 4],  # neighbors of atom 2
                [2, 4, 4],  # neighbors of atom 3
                [4, 4, 4],  # padding atom (neighbors itself)
            ],
            device=device,
        )

        data = {"coord": coord, "numbers": numbers, "mol_idx": mol_idx, "nbmat": nbmat}
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        # mask_i should mark the last atom as padding
        assert data["mask_i"][-1].item() is True
        assert data["_input_padded"].item() is True

        # mask_ij should identify neighbor entries pointing to padding
        assert data["mask_ij"].shape == nbmat.shape
        assert data["mask_ij"][0, 1].item() is True  # points to padding atom 4
        assert data["mask_ij"][0, 0].item() is False  # points to real atom 1

    def test_calc_masks_mode_2(self, device):
        """Test mask calculation for mode 2 (batched with 3D nbmat)."""
        B, N = 2, 4
        coord = torch.rand((B, N, 3), device=device)
        numbers = torch.tensor([[6, 1, 1, 0], [6, 1, 0, 0]], device=device)
        # 3D nbmat: (B, N, max_neighbors)
        nbmat = torch.tensor(
            [
                [[1, 2, 8], [0, 2, 8], [0, 1, 8], [8, 8, 8]],
                [[5, 6, 8], [4, 6, 8], [8, 8, 8], [8, 8, 8]],
            ],
            device=device,
        )

        data = {"coord": coord, "numbers": numbers, "nbmat": nbmat}
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        # mask_i should identify padding atoms (number=0)
        assert data["mask_i"][0, 3].item() is True
        assert data["mask_i"][1, 2].item() is True
        assert data["mask_i"][1, 3].item() is True
        assert data["_input_padded"].item() is True

        # mol_sizes should be correct
        assert data["mol_sizes"][0].item() == 3
        assert data["mol_sizes"][1].item() == 2

        # global sentinel and padding-target indices are masked per batch
        assert data["mask_ij"][0, 0, 2].item() is True
        assert data["mask_ij"][1, 0, 1].item() is True
        # padded center rows are fully masked
        assert data["mask_ij"][1, 2].all()

    def test_calc_masks_mode_2_masks_local_and_global_padding(self, device):
        numbers = torch.tensor([[6, 1, 1, 0], [6, 1, 0, 0]], device=device)
        nbmat_primary = torch.tensor(
            [
                [[1, 3, 8], [0, 3, 8], [0, 1, 8], [8, 8, 8]],
                [[5, 6, 8], [4, 6, 8], [8, 8, 8], [8, 8, 8]],
            ],
            device=device,
        )
        nbmat_lr = torch.tensor(
            [
                [[1, 2, 8], [0, 2, 8], [0, 1, 8], [8, 8, 8]],
                [[5, 7, 8], [4, 7, 8], [8, 8, 8], [8, 8, 8]],
            ],
            device=device,
        )

        data = {"numbers": numbers, "nbmat": nbmat_primary, "nbmat_lr": nbmat_lr}
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        assert data["mask_ij"][0, 0, 1].item() is True
        assert data["mask_ij"][1, 0, 1].item() is True
        assert data["mask_ij_lr"][0, 0, 2].item() is True
        assert data["mask_ij_lr"][1, 0, 1].item() is True
        assert data["mask_ij"][0, 3].all()
        assert data["mask_ij_lr"][1, 2].all()


class TestMaskIj:
    """Tests for mask_ij_ function."""

    def test_mask_ij_inplace(self, device):
        """Test in-place masking of pairwise tensor."""
        data = {
            "numbers": torch.tensor([[6, 1, 1]], device=device),
            "_nb_mode": torch.tensor(0),
        }
        data = nbops.calc_masks(data)

        x = torch.ones((1, 3, 3), device=device)
        nbops.mask_ij_(x, data, mask_value=0.0, inplace=True)

        # Diagonal should be masked
        assert x[0].diagonal().sum().item() == 0.0
        # Off-diagonal should be unchanged
        assert x[0, 0, 1].item() == 1.0

    def test_mask_ij_not_inplace(self, device):
        """Test non-inplace masking returns new tensor."""
        data = {
            "numbers": torch.tensor([[6, 1, 1]], device=device),
            "_nb_mode": torch.tensor(0),
        }
        data = nbops.calc_masks(data)

        x_orig = torch.ones((1, 3, 3), device=device)
        x_new = nbops.mask_ij_(x_orig, data, mask_value=0.0, inplace=False)

        # Original should be unchanged
        assert x_orig[0].diagonal().sum().item() == 3.0
        # New tensor should have masked values
        assert x_new[0].diagonal().sum().item() == 0.0

    def test_mask_ij_with_features(self, device):
        """Test masking tensor with extra feature dimensions."""
        data = {
            "numbers": torch.tensor([[6, 1, 1]], device=device),
            "_nb_mode": torch.tensor(0),
        }
        data = nbops.calc_masks(data)

        # Tensor with extra feature dimension
        x = torch.ones((1, 3, 3, 5), device=device)
        nbops.mask_ij_(x, data, mask_value=-1.0, inplace=True)

        # Diagonal should be masked for all features
        for i in range(3):
            assert (x[0, i, i, :] == -1.0).all()


class TestMaskI:
    """Tests for mask_i_ function."""

    def test_mask_i_mode_0_padded(self, padded_batch):
        """Test atomic masking for mode 0 with padding."""
        data = padded_batch.copy()
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        x = torch.ones((2, 3), device=padded_batch["coord"].device)
        nbops.mask_i_(x, data, mask_value=0.0, inplace=True)

        # First molecule (H2O) has no padding
        assert x[0].sum().item() == 3.0
        # Second molecule (H2) has one padding atom
        assert x[1, 2].item() == 0.0
        assert x[1, :2].sum().item() == 2.0

    def test_mask_i_mode_1(self, device):
        """Test atomic masking for mode 1."""
        N = 4
        numbers = torch.tensor([6, 1, 1, 0], device=device)
        mol_idx = torch.tensor([0, 0, 0, 1], device=device)
        nbmat = torch.randint(0, N, (N, 2), device=device)

        data = {"numbers": numbers, "mol_idx": mol_idx, "nbmat": nbmat}
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        x = torch.ones(N, device=device)
        nbops.mask_i_(x, data, mask_value=0.0, inplace=True)

        # Last atom (padding) should be masked
        assert x[-1].item() == 0.0
        assert x[:-1].sum().item() == 3.0

    def test_mask_i_mode_2(self, device):
        """Test atomic masking for mode 2.

        In mode 2, mask_i_ masks every atom where numbers == 0.
        """
        B, N = 2, 3
        numbers = torch.tensor([[6, 0, 1], [6, 1, 0]], device=device)
        nbmat = torch.randint(0, N, (B, N, 2), device=device)

        data = {"numbers": numbers, "nbmat": nbmat}
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        x = torch.ones((B, N), device=device)
        nbops.mask_i_(x, data, mask_value=0.0, inplace=True)

        assert x[0, 1].item() == 0.0
        assert x[1, 2].item() == 0.0
        # Non-padding positions should remain unmasked
        assert x[0, 0].item() == 1.0
        assert x[0, 2].item() == 1.0


class TestGetIj:
    """Tests for get_ij function."""

    def test_get_ij_mode_0(self, simple_molecule):
        """Test pairwise expansion for mode 0."""
        data = simple_molecule.copy()
        data = nbops.set_nb_mode(data)

        x = torch.tensor([[[1.0], [2.0], [3.0]]], device=simple_molecule["coord"].device)
        x_i, x_j = nbops.get_ij(x, data)

        # x_i should be (B, N, 1, features) - expanded along dim 2
        assert x_i.shape == (1, 3, 1, 1)
        # x_j should be (B, 1, N, features) - expanded along dim 1
        assert x_j.shape == (1, 1, 3, 1)

        # Check values
        assert x_i[0, 0, 0, 0].item() == 1.0
        assert x_j[0, 0, 0, 0].item() == 1.0
        assert x_j[0, 0, 2, 0].item() == 3.0

    def test_get_ij_mode_1(self, device):
        """Test pairwise extraction for mode 1."""
        N = 4
        numbers = torch.tensor([6, 1, 1, 0], device=device)
        mol_idx = torch.tensor([0, 0, 0, 1], device=device)
        nbmat = torch.tensor([[1, 2], [0, 2], [0, 1], [3, 3]], device=device)

        data = {"numbers": numbers, "mol_idx": mol_idx, "nbmat": nbmat, "_nb_mode": torch.tensor(1)}

        x = torch.tensor([[1.0], [2.0], [3.0], [0.0]], device=device)
        x_i, x_j = nbops.get_ij(x, data)

        # x_i: (N, 1, features)
        assert x_i.shape == (N, 1, 1)
        # x_j: (N, max_nb, features)
        assert x_j.shape == (N, 2, 1)

        # Check that x_j indexes correctly
        assert x_j[0, 0, 0].item() == 2.0  # neighbor 1 of atom 0
        assert x_j[0, 1, 0].item() == 3.0  # neighbor 2 of atom 0

    def test_get_ij_mode_2(self, device):
        """Test pairwise extraction for mode 2."""
        B, N = 2, 3
        numbers = torch.tensor([[6, 1, 0], [6, 1, 0]], device=device)
        nbmat = torch.tensor(
            [[[1, 2], [0, 2], [6, 6]], [[4, 5], [3, 5], [6, 6]]],
            device=device,
        )

        data = nbops.calc_masks({"numbers": numbers, "nbmat": nbmat, "_nb_mode": torch.tensor(2)})

        x = torch.tensor([[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]], device=device)
        x_i, x_j = nbops.get_ij(x, data)

        # x_i: (B, N, 1, features)
        assert x_i.shape == (B, N, 1, 1)
        # x_j: (B, N, max_nb, features)
        assert x_j.shape == (B, N, 2, 1)


class TestGetI:
    """Tests for get_i function."""

    def test_get_i_mode_0(self, simple_molecule):
        """Test get_i for mode 0 matches get_ij x_i component."""
        data = simple_molecule.copy()
        data = nbops.set_nb_mode(data)

        x = torch.tensor([[[1.0], [2.0], [3.0]]], device=simple_molecule["coord"].device)
        x_i_only = nbops.get_i(x, data)
        x_i, _x_j = nbops.get_ij(x, data)

        # Should match get_ij x_i component
        assert x_i_only.shape == x_i.shape
        assert torch.allclose(x_i_only, x_i)

        # x_i should be (B, N, 1, features) - expanded along dim 2
        assert x_i_only.shape == (1, 3, 1, 1)

    def test_get_i_mode_1(self, device):
        """Test get_i for mode 1 matches get_ij x_i component."""
        N = 4
        numbers = torch.tensor([6, 1, 1, 0], device=device)
        mol_idx = torch.tensor([0, 0, 0, 1], device=device)
        nbmat = torch.tensor([[1, 2], [0, 2], [0, 1], [3, 3]], device=device)

        data = {"numbers": numbers, "mol_idx": mol_idx, "nbmat": nbmat, "_nb_mode": torch.tensor(1)}

        x = torch.tensor([[1.0], [2.0], [3.0], [0.0]], device=device)
        x_i_only = nbops.get_i(x, data)
        x_i, _x_j = nbops.get_ij(x, data)

        # Should match get_ij x_i component
        assert x_i_only.shape == x_i.shape
        assert torch.allclose(x_i_only, x_i)

        # x_i: (N, 1, features)
        assert x_i_only.shape == (N, 1, 1)

    def test_get_i_mode_2(self, device):
        """Test get_i for mode 2 matches get_ij x_i component."""
        B, N = 2, 3
        numbers = torch.tensor([[6, 1, 0], [6, 1, 0]], device=device)
        nbmat = torch.tensor(
            [[[1, 2], [0, 2], [6, 6]], [[4, 5], [3, 5], [6, 6]]],
            device=device,
        )

        data = nbops.calc_masks({"numbers": numbers, "nbmat": nbmat, "_nb_mode": torch.tensor(2)})

        x = torch.tensor([[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]], device=device)
        x_i_only = nbops.get_i(x, data)
        x_i, _x_j = nbops.get_ij(x, data)

        # Should match get_ij x_i component
        assert x_i_only.shape == x_i.shape
        assert torch.allclose(x_i_only, x_i)

        # x_i: (B, N, 1, features)
        assert x_i_only.shape == (B, N, 1, 1)


class TestMolSum:
    """Tests for mol_sum function."""

    def test_mol_sum_mode_0(self, simple_molecule):
        """Test molecular summation for mode 0."""
        data = simple_molecule.copy()
        data = nbops.set_nb_mode(data)

        x = torch.tensor([[1.0, 2.0, 3.0]], device=simple_molecule["coord"].device)
        result = nbops.mol_sum(x, data)

        # Should sum over atoms (dim 1)
        assert result.shape == (1,)
        assert result.item() == 6.0

    def test_mol_sum_mode_0_batch(self, padded_batch):
        """Test molecular summation for batched mode 0."""
        data = padded_batch.copy()
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        x = torch.ones((2, 3), device=padded_batch["coord"].device)
        result = nbops.mol_sum(x, data)

        # Each batch sums over atoms
        assert result.shape == (2,)
        assert result[0].item() == 3.0
        assert result[1].item() == 3.0  # includes padding

    def test_mol_sum_mode_1(self, device):
        """Test molecular summation for mode 1."""
        numbers = torch.tensor([6, 1, 1, 6, 1, 0], device=device)
        mol_idx = torch.tensor([0, 0, 0, 1, 1, 2], device=device)

        data = {"numbers": numbers, "mol_idx": mol_idx, "_nb_mode": torch.tensor(1)}

        x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 0.0], device=device)
        result = nbops.mol_sum(x, data)

        # Should produce per-molecule sums
        assert result.shape == (3,)  # 2 real molecules + 1 padding
        assert result[0].item() == 6.0  # mol 0: 1+2+3
        assert result[1].item() == 9.0  # mol 1: 4+5
        assert result[2].item() == 0.0  # padding

    def test_mol_sum_mode_1_with_features(self, device):
        """Test molecular summation for mode 1 with feature dimension."""
        N = 4
        numbers = torch.tensor([6, 1, 1, 0], device=device)
        mol_idx = torch.tensor([0, 0, 0, 1], device=device)

        data = {"numbers": numbers, "mol_idx": mol_idx, "_nb_mode": torch.tensor(1)}

        x = torch.ones((N, 5), device=device)  # (N, features)
        result = nbops.mol_sum(x, data)

        assert result.shape == (2, 5)  # (num_mols, features)
        assert result[0, 0].item() == 3.0  # sum of 3 atoms

    def test_mol_sum_mode_1_matches_mode_0(self, device):
        """Test that packed (mode 1) mol_sum matches dense (mode 0) result."""
        torch.manual_seed(0)
        sizes = [3, 2, 4]
        B, N = len(sizes), max(sizes)
        n_total = sum(sizes) + 1  # trailing padding atom

        # dense batch (B, N) with zero-padded numbers and values
        numbers_dense = torch.zeros((B, N), dtype=torch.long, device=device)
        x_dense = torch.zeros((B, N), device=device)
        for b, s in enumerate(sizes):
            numbers_dense[b, :s] = torch.randint(1, 10, (s,), device=device)
            x_dense[b, :s] = torch.randn(s, device=device)
        data_dense = {"numbers": numbers_dense}
        data_dense = nbops.set_nb_mode(data_dense)
        data_dense = nbops.calc_masks(data_dense)

        # same batch in packed layout; padding atom carries the last mol index
        numbers_packed = torch.cat([numbers_dense[b, :s] for b, s in enumerate(sizes)])
        numbers_packed = torch.cat([numbers_packed, torch.zeros(1, dtype=torch.long, device=device)])
        x_packed = torch.cat([x_dense[b, :s] for b, s in enumerate(sizes)])
        x_packed = torch.cat([x_packed, torch.zeros(1, device=device)])
        mol_idx = torch.repeat_interleave(torch.arange(B, device=device), torch.tensor(sizes, device=device))
        mol_idx = torch.cat([mol_idx, mol_idx[-1:]])
        nbmat = torch.full((n_total, 2), n_total - 1, dtype=torch.long, device=device)
        data_packed = {"numbers": numbers_packed, "mol_idx": mol_idx, "nbmat": nbmat}
        data_packed = nbops.set_nb_mode(data_packed)
        data_packed = nbops.calc_masks(data_packed)

        res_dense = nbops.mol_sum(x_dense, data_dense)
        res_packed = nbops.mol_sum(x_packed, data_packed)

        assert res_packed.shape == res_dense.shape == (B,)
        assert torch.allclose(res_packed, res_dense, atol=1e-6)

    def test_mol_sum_mode_1_uses_cached_num_mol(self, device):
        """Test that calc_masks caches _num_mol on CPU and mol_sum uses it."""
        numbers = torch.tensor([6, 1, 1, 6, 1, 0], device=device)
        mol_idx = torch.tensor([0, 0, 0, 1, 1, 1], device=device)  # padding atom in last mol
        nbmat = torch.full((6, 2), 5, dtype=torch.long, device=device)

        data = {"numbers": numbers, "mol_idx": mol_idx, "nbmat": nbmat}
        data = nbops.set_nb_mode(data)
        data = nbops.calc_masks(data)

        # cached as a CPU tensor (same pattern as _nb_mode), so reading it
        # in mol_sum does not sync the GPU
        assert data["_num_mol"].device.type == "cpu"
        assert data["_num_mol"].item() == 2

        x = torch.ones(6, device=device)
        result = nbops.mol_sum(x, data)
        assert result.shape == (2,)

        # dicts not built through calc_masks fall back to mol_idx and cache
        bare = {"mol_idx": mol_idx, "_nb_mode": torch.tensor(1)}
        result_bare = nbops.mol_sum(x, bare)
        assert result_bare.shape == (2,)
        assert bare["_num_mol"].item() == 2
        assert torch.allclose(result_bare, result)

    def test_mol_sum_mode_2(self, device):
        """Test molecular summation for mode 2."""
        B, N = 2, 3
        numbers = torch.tensor([[6, 1, 1], [6, 1, 0]], device=device)
        nbmat = torch.randint(0, N, (B, N, 2), device=device)

        data = {"numbers": numbers, "nbmat": nbmat, "_nb_mode": torch.tensor(2)}

        x = torch.ones((B, N), device=device)
        result = nbops.mol_sum(x, data)

        # Should sum over dim 1
        assert result.shape == (B,)
        assert result[0].item() == 3.0
        assert result[1].item() == 3.0


class TestGradientFlow:
    """Tests to verify gradients flow correctly through nbops functions."""

    def test_mol_sum_gradient(self, device):
        """Test that gradients flow through mol_sum."""
        x = torch.tensor([[1.0, 2.0, 3.0]], device=device, requires_grad=True)
        data = {
            "numbers": torch.tensor([[6, 1, 1]], device=device),
            "_nb_mode": torch.tensor(0),
        }

        result = nbops.mol_sum(x, data)
        result.sum().backward()

        # Gradient should be 1 for all inputs
        assert x.grad is not None
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_mask_ij_gradient(self, device):
        """Test that gradients flow through mask_ij_ (not inplace)."""
        data = {
            "numbers": torch.tensor([[6, 1, 1]], device=device),
            "_nb_mode": torch.tensor(0),
        }
        data = nbops.calc_masks(data)

        x = torch.ones((1, 3, 3), device=device, requires_grad=True)
        x_masked = nbops.mask_ij_(x, data, mask_value=0.0, inplace=False)

        loss = x_masked.sum()
        loss.backward()

        # Gradient should be 1 for non-masked, 0 for masked (diagonal)
        assert x.grad is not None
        assert x.grad[0].diagonal().sum().item() == 0.0
        # Off-diagonal: 6 elements with grad=1
        assert x.grad[0].sum().item() == 6.0

    def test_get_ij_gradient_mode_0(self, device):
        """Test gradients through get_ij for mode 0."""
        x = torch.tensor([[[1.0], [2.0], [3.0]]], device=device, requires_grad=True)
        data = {"_nb_mode": torch.tensor(0)}

        x_i, x_j = nbops.get_ij(x, data)
        loss = (x_i * x_j).sum()
        loss.backward()

        assert x.grad is not None


def _global_mode2_data(
    device: torch.device,
    *,
    pad_neighbor: bool = False,
    suffixes: tuple[str, ...] = (),
    include_shifts: bool = False,
) -> dict[str, torch.Tensor]:
    """Build a small global-index mode-2 case with one trailing dummy per system."""
    B, N, M = 2, 4, 3
    sentinel = B * N
    coord = torch.arange(B * N * 3, device=device, dtype=torch.float32).reshape(B, N, 3)
    numbers = torch.tensor([[6, 1, 1, 0], [8, 1, 1, 0]], device=device)
    nbmat = torch.full((B, N, M), sentinel, device=device, dtype=torch.int64)
    for b in range(B):
        base = b * N
        nbmat[b, 0, :2] = torch.tensor([base + 1, base + 2], device=device)
        nbmat[b, 1, :2] = torch.tensor([base, base + 2], device=device)
        nbmat[b, 2, :2] = torch.tensor([base, base + 1], device=device)
    if pad_neighbor:
        nbmat[0, 0, 1] = N - 1
    data: dict[str, torch.Tensor] = {"coord": coord, "numbers": numbers, "nbmat": nbmat}
    if include_shifts:
        shifts = torch.zeros((*nbmat.shape, 3), device=device, dtype=torch.float32)
        data["shifts"] = shifts
    for suffix in suffixes:
        data[f"nbmat{suffix}"] = nbmat.clone()
        if include_shifts:
            data[f"shifts{suffix}"] = shifts.clone()
    return data


def test_global_mode2_gathers_distinct_batch_values(device):
    data = nbops.calc_masks(nbops.set_nb_mode(_global_mode2_data(device)))
    values = torch.tensor([[[10.0], [11.0], [12.0], [0.0]], [[20.0], [21.0], [22.0], [0.0]]], device=device)
    _x_i, x_j = nbops.get_ij(values, data)
    assert x_j[0, 0, 0, 0] == 11.0
    assert x_j[1, 0, 0, 0] == 21.0


def test_global_mode2_excludes_sentinel(device):
    data = nbops.calc_masks(nbops.set_nb_mode(_global_mode2_data(device)))
    values = torch.arange(8, device=device, dtype=torch.float32).reshape(2, 4, 1)
    _x_i, x_j = nbops.get_ij(values, data)
    assert x_j[0, 0, 2, 0] == 0.0
    assert x_j[1, 0, 2, 0] == 0.0


def test_global_mode2_masks_padded_neighbor(device):
    data = nbops.calc_masks(nbops.set_nb_mode(_global_mode2_data(device, pad_neighbor=True)))
    assert data["mask_ij"][0, 0, 1]
    assert data["_nbmat_gather"][0, 0, 1] == 0


def test_global_mode2_kernel_indices_exclude_padded_neighbor(device):
    data = nbops.calc_masks(nbops.set_nb_mode(_global_mode2_data(device, pad_neighbor=True)))
    assert data["_nbmat_kernel"][0, 0, 1] == data["nbmat"].shape[0] * data["nbmat"].shape[1]


def test_global_mode2_masks_padded_center(device):
    data = nbops.calc_masks(nbops.set_nb_mode(_global_mode2_data(device)))
    assert data["mask_ij"][0, -1].all()
    assert data["_nbmat_gather"][0, -1].eq(0).all()


def test_global_mode2_rejects_non_sentinel_padded_center_cpu():
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat"][0, -1, 0] = 0
    with pytest.raises(ValueError, match="padded center"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_local_batch1_index_cpu():
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat"][1, 0, 0] = 0
    with pytest.raises(ValueError, match="batch interval"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_interleaved_sentinel_cpu():
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat"][0, 0] = torch.tensor([1, 8, 2])
    with pytest.raises(ValueError, match=r"packed.*tail"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_interleaved_padded_neighbor_cpu():
    data = _global_mode2_data(torch.device("cpu"), pad_neighbor=True)
    data["nbmat"][0, 0, 2] = 2
    with pytest.raises(ValueError, match=r"packed.*tail"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_builds_independent_suffix_tensors(device):
    data = nbops.calc_masks(nbops.set_nb_mode(_global_mode2_data(device, suffixes=("_lr",))))
    assert data["mask_ij"] is not data["mask_ij_lr"]
    assert data["_nbmat_gather"] is not data["_nbmat_gather_lr"]


def test_global_mode2_reuses_exact_alias_int32(device):
    data = _global_mode2_data(device, suffixes=("_lr",))
    data["nbmat"] = data["nbmat"].to(torch.int32)
    data["nbmat_lr"] = data["nbmat"]
    data = nbops.calc_masks(nbops.set_nb_mode(data))
    assert data["_nbmat_gather"] is data["_nbmat_gather_lr"]


def test_global_mode2_reuses_exact_alias_int64(device):
    data = _global_mode2_data(device, suffixes=("_lr",))
    data["nbmat_lr"] = data["nbmat"]
    data = nbops.calc_masks(nbops.set_nb_mode(data))
    data["mask_i"] = data["numbers"] == 0
    nbops._prepare_mode2_neighbor_tensors(data)
    assert data["nbmat"] is data["nbmat_lr"]


def test_global_mode2_compile_alias_reuse_int32(device):
    data = _global_mode2_data(device, suffixes=("_lr",))
    data["nbmat"] = data["nbmat"].to(torch.int32)
    data["nbmat_lr"] = data["nbmat"]
    data = nbops.set_nb_mode(data)
    data["mask_i"] = data["numbers"] == 0
    nbops._prepare_mode2_neighbor_tensors(data)
    assert data["_nbmat_gather"] is data["_nbmat_gather_lr"]


def test_global_mode2_compile_alias_reuse_int64(device):
    data = _global_mode2_data(device, suffixes=("_lr",))
    data["nbmat_lr"] = data["nbmat"]
    data = nbops.set_nb_mode(data)
    data["mask_i"] = data["numbers"] == 0
    nbops._prepare_mode2_neighbor_tensors(data)
    assert data["_nbmat_kernel"] is data["_nbmat_kernel_lr"]


def test_global_mode2_rejects_bool_neighbors():
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat"] = data["nbmat"].to(torch.bool)
    with pytest.raises(ValueError, match="integer dtype"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_unsigned_neighbors():
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat"] = data["nbmat"].to(torch.uint8)
    with pytest.raises(ValueError, match="signed"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_float_neighbors():
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat"] = data["nbmat"].to(torch.float32)
    with pytest.raises(ValueError, match="integer dtype"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_complex_neighbors():
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat"] = data["nbmat"].to(torch.complex64)
    with pytest.raises(ValueError, match="integer dtype"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_int32_capacity_overflow():
    n = torch.iinfo(torch.int32).max + 1
    data = {
        "coord": torch.empty((1, n, 3), device="meta"),
        "numbers": torch.empty((1, n), dtype=torch.int64, device="meta"),
        "nbmat": torch.empty((1, n, 1), dtype=torch.int64, device="meta"),
    }
    with pytest.raises(ValueError, match="int32"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_mismatched_shift_shape():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["shifts"] = torch.zeros(2, 4, 2, 3)
    with pytest.raises(ValueError, match="shifts"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_orphan_shift():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    del data["nbmat"]
    with pytest.raises(ValueError, match="matching"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_missing_final_dummy():
    data = _global_mode2_data(torch.device("cpu"))
    data["numbers"][:, -1] = 6
    with pytest.raises(ValueError, match="final dummy"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_noncontiguous_atom_padding():
    data = _global_mode2_data(torch.device("cpu"))
    data["numbers"][0, 1] = 0
    with pytest.raises(ValueError, match="contiguous"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_noncontiguous_coord():
    data = _global_mode2_data(torch.device("cpu"))
    data["coord"] = torch.zeros((4, 2, 3)).transpose(0, 1)
    with pytest.raises(ValueError, match="flatten"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_noncontiguous_numbers():
    data = _global_mode2_data(torch.device("cpu"))
    data["numbers"] = torch.tensor([[6, 8], [1, 1], [1, 1], [0, 0]]).transpose(0, 1)
    with pytest.raises(ValueError, match="flatten"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_noncontiguous_nbmat():
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat"] = torch.zeros((4, 2, 3), dtype=torch.int64).transpose(0, 1)
    with pytest.raises(ValueError, match="flatten"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_noncontiguous_shifts():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = torch.eye(3).repeat(2, 1, 1)
    data["pbc"] = torch.ones((2, 3), dtype=torch.bool)
    data["shifts"] = torch.zeros((4, 2, 3, 3)).transpose(0, 1)
    with pytest.raises(ValueError, match="flatten"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_normalizes_single_periodic_geometry():
    data = {"cell": torch.eye(3), "pbc": torch.ones(3, dtype=torch.bool)}
    nbops.normalize_mode2_periodic_geometry(data, B=1)
    assert data["cell"].shape == (1, 3, 3)
    assert data["pbc"].shape == (1, 3)


def test_global_mode2_preserves_batched_periodic_geometry():
    data = _global_mode2_data(torch.device("cpu"))
    cell = torch.stack([torch.eye(3), torch.eye(3) * 2])
    pbc = torch.ones((2, 3), dtype=torch.bool)
    data["cell"] = cell
    data["pbc"] = pbc
    nbops.normalize_mode2_periodic_geometry(data, B=2)
    assert data["cell"] is cell
    assert data["pbc"] is pbc


def test_global_mode2_rejects_pbc_without_cell():
    data = _global_mode2_data(torch.device("cpu"))
    data["pbc"] = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="cell"):
        nbops.normalize_mode2_periodic_geometry(data, B=2)


def test_global_mode2_rejects_shifts_without_cell():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    with pytest.raises(ValueError, match="cell"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_partial_pbc():
    data = _global_mode2_data(torch.device("cpu"))
    data["cell"] = torch.eye(3).repeat(2, 1, 1)
    data["pbc"] = torch.tensor([True, False, True])
    with pytest.raises(ValueError, match="full-3D"):
        nbops.normalize_mode2_periodic_geometry(data, B=2)


def test_global_mode2_rejects_missing_periodic_shifts():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = torch.eye(3).repeat(2, 1, 1)
    data["pbc"] = torch.ones((2, 3), dtype=torch.bool)
    del data["shifts"]
    with pytest.raises(ValueError, match="shifts"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_fractional_periodic_shifts():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = torch.eye(3).repeat(2, 1, 1)
    data["pbc"] = torch.ones((2, 3), dtype=torch.bool)
    data["shifts"][0, 0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="integral"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_shift_int32_overflow():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = torch.eye(3).repeat(2, 1, 1)
    data["pbc"] = torch.ones((2, 3), dtype=torch.bool)
    data["shifts"][0, 0, 0, 0] = float(torch.iinfo(torch.int32).max) + 1
    with pytest.raises(ValueError, match="int32"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_nonzero_sentinel_shift():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = torch.eye(3).repeat(2, 1, 1)
    data["pbc"] = torch.ones((2, 3), dtype=torch.bool)
    data["shifts"][0, 0, 2, 0] = 1
    with pytest.raises(ValueError, match="sentinel"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_nonzero_padded_neighbor_shift():
    data = _global_mode2_data(torch.device("cpu"), pad_neighbor=True, include_shifts=True)
    data["cell"] = torch.eye(3).repeat(2, 1, 1)
    data["pbc"] = torch.ones((2, 3), dtype=torch.bool)
    data["shifts"][0, 0, 1, 0] = 1
    with pytest.raises(ValueError, match="padded-neighbor"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_rejects_nonzero_padded_center_shift():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = torch.eye(3).repeat(2, 1, 1)
    data["pbc"] = torch.ones((2, 3), dtype=torch.bool)
    data["shifts"][0, -1, 0, 0] = 1
    with pytest.raises(ValueError, match="padded center"):
        nbops.validate_mode2_nbmat_raw(data, suffix="")


def test_global_mode2_preserves_mode0_and_mode1(device):
    mode0 = nbops.set_nb_mode({"numbers": torch.ones((1, 2), device=device)})
    mode1 = nbops.set_nb_mode({"numbers": torch.ones(3, device=device), "nbmat": torch.zeros((3, 1), device=device)})
    assert nbops.get_nb_mode(mode0) == 0
    assert nbops.get_nb_mode(mode1) == 1


def test_global_mode2_convert_local_success_is_immutable():
    local = torch.tensor([[[1, 2, 0], [0, 2, 0], [0, 0, 0], [0, 0, 0]]] * 2, dtype=torch.int64)
    padding = torch.tensor([[[False, False, True], [False, False, True], [True, True, True], [True, True, True]]] * 2)
    local_before = local.clone()
    padding_before = padding.clone()
    global_nbmat = nbops.convert_mode2_local_to_global(local, padding_mask=padding)
    assert torch.equal(global_nbmat[0, 0], torch.tensor([1, 2, 8]))
    assert torch.equal(global_nbmat[1, 0], torch.tensor([5, 6, 8]))
    assert torch.equal(local, local_before)
    assert torch.equal(padding, padding_before)


def test_global_mode2_convert_local_rejects_non_tail_mask():
    local = torch.zeros((1, 2, 3), dtype=torch.int64)
    padding = torch.tensor([[[False, True, False], [False, False, True]]])
    with pytest.raises(ValueError, match="tail"):
        nbops.convert_mode2_local_to_global(local, padding_mask=padding)


def test_global_mode2_convert_local_rejects_out_of_range():
    local = torch.tensor([[[1, 2, 4], [0, 0, 0]]], dtype=torch.int64)
    padding = torch.tensor([[[False, False, False], [True, True, True]]])
    with pytest.raises(ValueError, match="range"):
        nbops.convert_mode2_local_to_global(local, padding_mask=padding)


def test_global_mode2_convert_local_requires_final_dummy_center():
    local = torch.zeros((1, 3, 1), dtype=torch.int32)
    padding = torch.zeros((1, 3, 1), dtype=torch.bool)
    with pytest.raises(ValueError, match="final dummy"):
        nbops.convert_mode2_local_to_global(local, padding_mask=padding)


def test_global_mode2_convert_local_upcasts_before_global_arithmetic():
    local = torch.zeros((2, 20_000, 1), dtype=torch.int16)
    padding = torch.ones_like(local, dtype=torch.bool)
    padding[:, :-1] = False
    local[:, :-1] = 0
    result = nbops.convert_mode2_local_to_global(local, padding_mask=padding)
    assert result.dtype == torch.int32
    assert result[1, 0, 0] == 20_000


def test_global_mode2_private_preparation_matches_calc_masks(device):
    expected = nbops.calc_masks(nbops.set_nb_mode(_global_mode2_data(device)))
    actual = nbops.set_nb_mode(_global_mode2_data(device))
    actual["mask_i"] = actual["numbers"] == 0
    nbops._prepare_mode2_neighbor_tensors(actual)
    for key in ("mask_ij", "_nbmat_gather", "_nbmat_kernel"):
        assert torch.equal(actual[key], expected[key])


def test_global_mode2_rejects_suffix_device_mismatch():
    data = _global_mode2_data(torch.device("cpu"), suffixes=("_lr",))
    data["nbmat_lr"] = data["nbmat_lr"].to("meta")
    with pytest.raises(ValueError, match="same device"):
        nbops.validate_mode2_nbmat_raw(data, suffix="_lr")


def test_global_mode2_rejects_mixed_primary_and_suffix_rank():
    data = _global_mode2_data(torch.device("cpu"), suffixes=("_lr",))
    data["nbmat"] = data["nbmat"][0]
    with pytest.raises(ValueError, match="rank"):
        nbops.validate_neighbor_suffix_layout(data)


def test_global_mode2_rejects_suffix_only_3d_matrix():
    data = _global_mode2_data(torch.device("cpu"))
    suffix_only = {"coord": data["coord"], "numbers": data["numbers"], "nbmat_lr": data["nbmat"]}
    with pytest.raises(ValueError, match="primary nbmat"):
        nbops.validate_neighbor_suffix_layout(suffix_only)


def test_global_mode2_rejects_nonfinite_coordinates_cpu():
    """Dummy rows enter the Ewald structure factor with zero charge; a NaN
    coordinate there still poisons the reciprocal-space sum, so it is rejected
    up front."""
    data = _global_mode2_data(torch.device("cpu"))
    data["coord"][0, 3, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        nbops.validate_mode2_input(data)


def test_global_mode2_validate_input_accepts_valid_batch_without_marking():
    data = _global_mode2_data(torch.device("cpu"), suffixes=("_lr", "_coulomb"))
    nbops.validate_mode2_input(data)
    assert not nbops.consume_mode2_validated(data)


def test_global_mode2_validation_mark_is_consumed_once():
    data = _global_mode2_data(torch.device("cpu"))
    nbops.mark_mode2_validated(data)
    assert nbops.consume_mode2_validated(data)
    assert nbops.consume_mode2_validated(data) is False
    assert "_mode2_validated" not in data


def test_global_mode2_mark_ignores_flat_input():
    data = {"nbmat": torch.zeros((4, 3), dtype=torch.int64)}
    nbops.mark_mode2_validated(data)
    assert "_mode2_validated" not in data


def test_global_mode2_validate_input_dedups_aliased_suffixes(monkeypatch):
    data = _global_mode2_data(torch.device("cpu"))
    data["nbmat_lr"] = data["nbmat"]
    data["nbmat_coulomb"] = data["nbmat"]
    data["nbmat_dftd3"] = data["nbmat"].clone()
    calls: list[str] = []
    original = nbops.validate_mode2_nbmat_raw

    def spy(data, *, suffix):
        calls.append(suffix)
        return original(data, suffix=suffix)

    monkeypatch.setattr(nbops, "validate_mode2_nbmat_raw", spy)
    nbops.validate_mode2_input(data)
    assert sorted(calls) == ["", "_dftd3"]


def _dynamo_disabled() -> bool:
    """True when ``torch.compile`` is a no-op in this environment.

    torch reads ``TORCH_COMPILE_DISABLE`` into ``config.disable`` at import and
    checks ``TORCHDYNAMO_DISABLE`` (the CI torch-matrix setting) at ``optimize()``
    time, so both must be consulted; ``torch._dynamo.explain`` reports -1 graph
    breaks when nothing was traced.
    """
    return bool(torch._dynamo.config.disable) or os.environ.get("TORCHDYNAMO_DISABLE", "") == "1"


@pytest.mark.skipif(_dynamo_disabled(), reason="torch.compile is disabled in this environment")
def test_global_mode2_validation_traces_without_graph_breaks_cpu():
    """Validation must not fall back to ``Tensor.item()`` under torch.compile:
    the CPU eager path raises ``ValueError`` from ``.item()``, the compiled
    path queues ``torch._assert_async`` and raises ``RuntimeError``."""
    torch._dynamo.reset()

    def prepare(data):
        # The model's entry sequence: consume the calculator's mark or validate.
        if not nbops.consume_mode2_validated(data):
            nbops.validate_mode2_input(data)
        return nbops.calc_masks(nbops.set_nb_mode(data))["mask_ij"]

    explanation = torch._dynamo.explain(prepare)(_global_mode2_data(torch.device("cpu")))
    assert explanation.graph_break_count == 0, explanation.break_reasons
    marked = _global_mode2_data(torch.device("cpu"))
    nbops.mark_mode2_validated(marked)
    explanation = torch._dynamo.explain(prepare)(marked)
    assert explanation.graph_break_count == 0, explanation.break_reasons

    # aot_eager keeps the trace honest without inductor's C++ compile step.
    compiled = torch.compile(prepare, fullgraph=True, backend="aot_eager")
    eager = prepare(_global_mode2_data(torch.device("cpu")))
    torch.testing.assert_close(compiled(_global_mode2_data(torch.device("cpu"))), eager)

    bad = _global_mode2_data(torch.device("cpu"))
    bad["nbmat"][0, 3, 0] = 1  # padded center row must contain only the sentinel
    with pytest.raises(RuntimeError):
        torch.compile(prepare, fullgraph=True, backend="aot_eager")(bad)


@pytest.mark.parametrize("cell_shape", [(3, 3), (1, 3, 3)])
def test_global_mode2_normalizes_shared_cell_for_batch(cell_shape):
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = (torch.eye(3) * 10.0).reshape(cell_shape)
    nbops.validate_mode2_input(data)
    assert data["cell"].shape == (2, 3, 3)
    assert data["pbc"].shape == (2, 3)
    torch.testing.assert_close(data["cell"][1], torch.eye(3) * 10.0)


def test_global_mode2_rejects_cell_batch_mismatch():
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = (torch.eye(3) * 10.0).expand(3, -1, -1)
    with pytest.raises(ValueError, match="cell must have shape"):
        nbops.validate_mode2_input(data)


@pytest.mark.parametrize("shifts_dtype", [torch.int8, torch.int16, torch.int32, torch.int64, torch.float32])
def test_global_mode2_accepts_every_supported_shifts_dtype(shifts_dtype):
    """Integer shifts are advertised as valid input, so every width must pass.

    The int32 range check used to compare against ``2**31``, which wraps in any
    dtype narrower than int64 and made the comparison false for every element.
    """
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    data["cell"] = torch.eye(3) * 10.0
    data["shifts"] = data["shifts"].to(shifts_dtype)
    nbops.validate_mode2_input(data)


def test_global_mode2_rejects_singular_cell():
    """A zero cell has no reciprocal lattice; catch it instead of returning nan."""
    data = _global_mode2_data(torch.device("cpu"), include_shifts=True)
    cell = (torch.eye(3) * 10.0).unsqueeze(0).repeat(2, 1, 1)
    cell[1] = 0.0
    data["cell"] = cell
    with pytest.raises(ValueError, match="non-singular"):
        nbops.validate_mode2_input(data)


# =============================================================================
# Fixed-order reductions for deterministic=True (issue #160)
# =============================================================================


def _packed_data(device, n_atoms: int = 40, max_nb: int = 12, n_mol: int = 3, seed: int = 0) -> dict:
    """Mode-1 data with random neighbor rows, a padding row, and sorted mol_idx."""
    g = torch.Generator().manual_seed(seed)
    n = n_atoms + 1  # trailing padding atom
    nbmat = torch.randint(0, n_atoms, (n, max_nb), generator=g)
    counts = torch.randint(0, max_nb + 1, (n,), generator=g)
    nbmat[torch.arange(max_nb).unsqueeze(0) >= counts.unsqueeze(1)] = n - 1
    nbmat[-1] = n - 1
    mol_idx = torch.sort(torch.randint(0, n_mol, (n_atoms,), generator=g)).values
    mol_idx[-1] = n_mol - 1
    mol_idx = torch.cat([mol_idx, mol_idx[-1:]])
    numbers = torch.ones(n, dtype=torch.long)
    numbers[-1] = 0
    data = {"nbmat": nbmat.to(device), "mol_idx": mol_idx.to(device), "numbers": numbers.to(device)}
    data = nbops.set_nb_mode(data)
    return nbops.calc_masks(data)


_FIXED_ORDER_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")),
]


class TestFixedOrderReductions:
    """``deterministic=True`` routes gathers and per-molecule sums through sorted-segment sums."""

    def test_gather_matches_index_select(self, device):
        data = _packed_data(device)
        x = torch.randn(data["nbmat"].shape[0], 5, device=device, dtype=torch.float64, requires_grad=True)
        ref = x.index_select(0, data["nbmat"].flatten())
        out = nbops.fixed_order_gather(x, data, "nbmat")
        assert torch.equal(out, ref)
        go = torch.randn_like(ref)
        (g_ref,) = torch.autograd.grad(ref, x, go)
        (g_out,) = torch.autograd.grad(out, x, go)
        torch.testing.assert_close(g_out, g_ref)

    @pytest.mark.parametrize("shape", [(), (4,), (2, 3)])
    def test_sum_matches_scatter_add(self, device, shape):
        data = _packed_data(device)
        idx = data["mol_idx"].long()
        x = torch.randn(idx.shape[0], *shape, device=device, dtype=torch.float64)
        ref = torch.zeros(3, *shape, device=device, dtype=x.dtype).index_add_(0, idx, x)
        torch.testing.assert_close(nbops.fixed_order_sum(x, data, "mol_idx", 3), ref)

    def test_empty_segment_sums_to_zero(self, device):
        data = {"mol_idx": torch.tensor([0, 0, 2, 2], device=device)}
        out = nbops.fixed_order_sum(torch.ones(4, device=device), data, "mol_idx", 3)
        assert out.tolist() == [2.0, 0.0, 2.0]

    def test_unsorted_index(self, device):
        data = {"idx": torch.tensor([2, 0, 1, 0, 2, 2], device=device)}
        x = torch.arange(6.0, device=device)
        ref = torch.zeros(3, device=device).index_add_(0, data["idx"], x)
        assert torch.equal(nbops.fixed_order_sum(x, data, "idx", 3), ref)

    def test_gradcheck_through_second_order(self):
        data = _packed_data("cpu", n_atoms=8, max_nb=4)
        x = torch.randn(data["nbmat"].shape[0], 2, dtype=torch.float64, requires_grad=True)
        y = torch.randn(data["mol_idx"].shape[0], 2, dtype=torch.float64, requires_grad=True)
        n_mol = int(data["mol_idx"].max()) + 1
        assert torch.autograd.gradcheck(lambda t: nbops.fixed_order_gather(t, data, "nbmat"), (x,))
        assert torch.autograd.gradgradcheck(lambda t: nbops.fixed_order_gather(t, data, "nbmat") ** 2, (x,))
        assert torch.autograd.gradcheck(lambda t: nbops.fixed_order_sum(t, data, "mol_idx", n_mol), (y,))
        assert torch.autograd.gradgradcheck(lambda t: nbops.fixed_order_sum(t**2, data, "mol_idx", n_mol), (y,))

    def test_vmap_over_vjp(self):
        """Hessians vmap over a vjp of the force graph (``derivatives.calculate_hessian``)."""
        data = _packed_data("cpu", n_atoms=6, max_nb=4)
        x = torch.randn(data["nbmat"].shape[0], dtype=torch.float64, requires_grad=True)
        n_mol = int(data["mol_idx"].max()) + 1

        def energy(t, fixed):
            if fixed:
                x_j = nbops.fixed_order_gather(t, data, "nbmat")
                return nbops.fixed_order_sum(x_j.view(t.shape[0], -1).sum(-1) ** 2 * t, data, "mol_idx", n_mol).sum()
            x_j = t.index_select(0, data["nbmat"].flatten())
            e = x_j.view(t.shape[0], -1).sum(-1) ** 2 * t
            return torch.zeros(n_mol, dtype=t.dtype).index_add(0, data["mol_idx"].long(), e).sum()

        hessians = []
        for fixed in (False, True):
            (grad,) = torch.autograd.grad(energy(x, fixed), x, create_graph=True)
            eye = torch.eye(x.shape[0], dtype=x.dtype)
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # no per-sample vmap fallback
                hessians.append(
                    torch.func.vmap(lambda v, g=grad: torch.autograd.grad(g, x, v, retain_graph=True)[0])(eye)
                )
        torch.testing.assert_close(hessians[1], hessians[0])

    def test_plan_is_cached_and_rebuilt_when_index_changes(self):
        data = _packed_data("cpu")
        x = torch.randn(data["nbmat"].shape[0], 3)
        nbops.fixed_order_gather(x, data, "nbmat")
        assert all(isinstance(v, torch.Tensor) for v in data.values())
        order = data["_fixed_order_nbmat_order"]
        nbops.fixed_order_gather(x, data, "nbmat")
        assert data["_fixed_order_nbmat_order"] is order
        data["nbmat"] = data["nbmat"].flip(0)
        out = nbops.fixed_order_gather(x, data, "nbmat")
        assert data["_fixed_order_nbmat_order"] is not order
        assert torch.equal(out, x.index_select(0, data["nbmat"].flatten()))

    @pytest.mark.parametrize("device", _FIXED_ORDER_DEVICES)
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("mutate", ["copy_", "setitem"])
    def test_plan_is_rebuilt_after_in_place_index_change(self, device, dtype, mutate):
        """The cache is keyed on the version counter, not only on tensor identity."""
        n_rows = 5
        data = {"idx": torch.tensor([4, 0, 1, 0, 2, 4, 3, 1], device=device, dtype=dtype)}
        x = torch.randn(n_rows, 3, device=device, dtype=torch.float64, requires_grad=True)
        y = torch.randn(data["idx"].shape[0], 3, device=device, dtype=torch.float64, requires_grad=True)
        nbops.fixed_order_gather(x, data, "idx")
        nbops.fixed_order_sum(y, data, "idx", n_rows)
        order = data["_fixed_order_idx_order"]
        src = data["idx"]
        if mutate == "copy_":
            src.copy_(torch.tensor([1, 1, 3, 2, 0, 0, 4, 2], device=device, dtype=dtype))
        else:
            src[0] = 3
            src[-1] = 0
        assert data["idx"] is src  # same object: only the version counter changed
        ref_idx = src.long()
        go = torch.randn(ref_idx.shape[0], 3, device=device, dtype=torch.float64)
        gather = nbops.fixed_order_gather(x, data, "idx")
        assert data["_fixed_order_idx_order"] is not order
        assert torch.equal(gather, x.index_select(0, ref_idx))
        (g_gather,) = torch.autograd.grad(gather, x, go)
        torch.testing.assert_close(g_gather, torch.zeros_like(x).index_add(0, ref_idx, go))
        gs = torch.randn(n_rows, 3, device=device, dtype=torch.float64)
        total = nbops.fixed_order_sum(y, data, "idx", n_rows)
        torch.testing.assert_close(total, torch.zeros(n_rows, 3, device=device, dtype=y.dtype).index_add(0, ref_idx, y))
        (g_sum,) = torch.autograd.grad(total, y, gs)
        assert torch.equal(g_sum, gs.index_select(0, ref_idx))

    def test_plan_rebuilt_when_num_rows_changes(self):
        data = {"idx": torch.tensor([0, 1, 1])}
        assert nbops.fixed_order_sum(torch.ones(3), data, "idx", 2).tolist() == [1.0, 2.0]
        assert nbops.fixed_order_sum(torch.ones(3), data, "idx", 4).tolist() == [1.0, 2.0, 0.0, 0.0]

    @pytest.mark.parametrize("device", _FIXED_ORDER_DEVICES)
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("trailing", [(), (2,)])
    def test_half_precision_accumulates_in_fp32(self, device, dtype, trailing):
        """A serial fp16 sum of ones stops at 2048 (bf16 at 256); 4096 is exact in both."""
        n = 4096
        data = {"idx": torch.zeros(n, dtype=torch.long, device=device)}
        ones = torch.ones(n, *trailing, device=device, dtype=dtype)
        out = nbops.fixed_order_sum(ones, data, "idx", 1)
        assert out.dtype == dtype
        assert torch.equal(out, torch.full((1, *trailing), 4096.0, device=device, dtype=dtype))
        # The gather backward is the same segment sum.
        x = torch.ones(1, *trailing, device=device, dtype=dtype, requires_grad=True)
        (grad,) = torch.autograd.grad(nbops.fixed_order_gather(x, data, "idx"), x, ones)
        assert grad.dtype == dtype
        assert torch.equal(grad, torch.full_like(x, 4096.0))

    @pytest.mark.parametrize("bad", [-1, 3])
    def test_out_of_range_index_raises(self, bad):
        """An index outside [0, num_rows) must not be dropped or shift other slots (CPU raises at once)."""
        data = {"idx": torch.tensor([0, bad, 1, 2])}
        with pytest.raises(RuntimeError, match="outside"):
            nbops.fixed_order_sum(torch.ones(4), data, "idx", 3)

    def test_empty_index(self, device):
        data = {"idx": torch.zeros(0, dtype=torch.long, device=device)}
        out = nbops.fixed_order_sum(torch.ones(0, 2, device=device), data, "idx", 3)
        assert torch.equal(out, torch.zeros(3, 2, device=device))
        assert nbops.fixed_order_gather(torch.ones(3, 2, device=device), data, "idx").shape == (0, 2)

    @pytest.mark.skipif(_dynamo_disabled(), reason="torch.compile is disabled in this environment")
    def test_compiles_fullgraph_without_cache(self):
        """Under torch.compile the version counter is not traceable; the plan is rebuilt, not cached."""
        data = {"idx": torch.tensor([2, 0, 1, 0, 2])}
        x = torch.arange(3.0, dtype=torch.float64, requires_grad=True)

        def f(t, d):
            return nbops.fixed_order_sum(nbops.fixed_order_gather(t, d, "idx") ** 2, d, "idx", 3)

        out = torch.compile(f, backend="aot_eager", fullgraph=True)(x, data)
        assert "_fixed_order_idx_key" not in data
        torch.testing.assert_close(out, f(x, dict(data)))

    def test_inference_mode_skips_version_cache(self):
        """Inference tensors do not track _version; skip caching cleanly instead of raising."""
        with torch.inference_mode():
            data = {"idx": torch.tensor([2, 0, 1, 0, 2])}
            x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
            gathered = nbops.fixed_order_gather(x, data, "idx")
            summed = nbops.fixed_order_sum(gathered, data, "idx", 3)
            assert "_fixed_order_idx_key" not in data
            torch.testing.assert_close(gathered, x.index_select(0, data["idx"]))
            expected = torch.zeros_like(x).index_add(0, data["idx"], gathered)
            torch.testing.assert_close(summed, expected)

    @pytest.mark.parametrize("mode", [1, 2])
    def test_get_ij_and_mol_sum_match_default(self, device, mode):
        if mode == 1:
            data = _packed_data(device)
            x = torch.randn(data["nbmat"].shape[0], 4, device=device, dtype=torch.float64, requires_grad=True)
        else:
            data = _global_mode2_data(torch.device(device))
            data = nbops.calc_masks(nbops.set_nb_mode(data))
            x = torch.randn(*data["numbers"].shape, 4, device=device, dtype=torch.float64, requires_grad=True)
        det = {**data, "_deterministic": torch.tensor(True)}
        results = []
        for d in (data, det):
            _, x_j = nbops.get_ij(x, d)
            e = nbops.mol_sum((x_j.sum(-2) * x).sum(-1), d)
            (grad,) = torch.autograd.grad(e.sum(), x)
            results.append((x_j, e, grad))
        for ref, out in zip(*results, strict=True):
            torch.testing.assert_close(out, ref)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA atomics are what is being replaced")
    def test_cuda_backward_bitwise_repeatable(self):
        """Many slots per row: the default index_add backward rounds differently run to run."""
        n = 4096
        g = torch.Generator(device="cuda").manual_seed(0)
        data = {"nbmat": torch.randint(0, 8, (n, 64), device="cuda", generator=g)}
        x = torch.randn(n, 16, device="cuda", requires_grad=True, generator=g)
        go = torch.randn(n * 64, 16, device="cuda", generator=g)
        grads = [torch.autograd.grad(nbops.fixed_order_gather(x, data, "nbmat"), x, go)[0] for _ in range(10)]
        assert all(torch.equal(gr, grads[0]) for gr in grads[1:])
        sums = [nbops.fixed_order_sum(go, data, "nbmat", n) for _ in range(10)]
        assert all(torch.equal(s, sums[0]) for s in sums[1:])

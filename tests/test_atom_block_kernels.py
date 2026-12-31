"""Kernels on blocks of atoms (``aimnet.kernels.atom_blocks_wp``) against the canonical modules in float64."""

import math

import pytest
import torch
import warp as wp
from torch import nn

from aimnet import nbops, ops
from aimnet.calculators.neighbor_buffers import ReusableAtomBlocks
from aimnet.modules.aev import AEVSV, ConvSV
from aimnet.modules.lr import DFTD3, LRCoulomb, SRCoulomb

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
# Sizes that are no multiple of a block, single atoms, and structures with (above 64 atoms) or without spatial ordering.
SIZES = [[1], [2], [7, 1, 66, 30], [131]]
LARGE = [5, 1000]  # the neighbor search tests 512 atoms per round, and Coulomb sums 1,024 terms in float32


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, cuda])])
def device(request, monkeypatch):
    """The kernels need many threads per block. Warp 1.18 and newer offer them on the CPU as an experimental option."""
    if request.param == "cpu":
        if not hasattr(wp.config, "enable_cpu_blocks"):
            pytest.skip("this version of Warp runs one thread per block on the CPU")
        monkeypatch.setattr(wp.config, "enable_cpu_blocks", True)
    return torch.device(request.param)


def _structures(sizes, padded=False, dummies=1, seed=0):
    """Random atoms at least 0.9 A apart: coordinates (T, 3), numbers (T,). Padding atoms have NaN coordinates."""
    generator = torch.Generator().manual_seed(seed)
    coord = []
    for n in sizes:
        side = math.ceil(n ** (1 / 3))
        grid = torch.cartesian_prod(*[torch.arange(float(side))] * 3)[torch.randperm(side**3, generator=generator)[:n]]
        coord.append(2.1 * grid + 1.2 * torch.rand((n, 3), generator=generator))
    coord = torch.cat([*coord, torch.zeros(dummies, 3)])
    numbers = torch.tensor([1, 6, 7, 8])[torch.randint(4, (len(coord),), generator=generator)]
    if padded:
        padding = torch.rand(len(coord), generator=generator) < 0.25
        padding[0] = True  # an unused place of a list must not read a NaN from the first row
        numbers[padding], coord[padding] = 0, float("nan")
    numbers[len(coord) - dummies :] = 0
    return coord, numbers


def _blocks(coord, numbers, sizes, padded=False, cutoff=5.0):
    buffers = ReusableAtomBlocks(cutoff, sizes, len(coord), max(sizes), coord.device, padded)
    return buffers.fill(coord, numbers)


def _each(sizes, coord, numbers):
    """The real atoms of every structure as one dense float64 system, with their rows."""
    for n, start in zip(sizes, torch.tensor([0, *sizes]).cumsum(0).tolist(), strict=False):
        rows = start + numbers[start : start + n].nonzero().flatten()
        data = {"coord": coord[rows].double()[None], "numbers": numbers[rows][None], "charge": coord.new_zeros(1)}
        nbops.set_nb_mode(data)
        nbops.calc_masks(data)
        yield rows, data


def _with_all_pairs(data):
    """The same system as packed input, whose neighbor lists hold every pair."""
    n, device = data["numbers"].shape[1], data["numbers"].device
    pairs = torch.arange(n, device=device).expand(n, n)[~torch.eye(n, dtype=torch.bool, device=device)].view(n, n - 1)
    nbmat = torch.cat((pairs, pairs.new_full((1, n - 1), n)))
    flat = {key: torch.cat((data[key][0], torch.zeros_like(data[key][0, :1]))) for key in ("coord", "numbers")}
    flat |= {"mol_idx": torch.zeros_like(flat["numbers"]), "charge": data["charge"], "nbmat": nbmat, "nbmat_lr": nbmat}
    nbops.set_nb_mode(flat)
    nbops.calc_masks(flat)
    return flat


def _close(actual, expected, rtol=2e-6):
    """Relative to the norm: sums of float32 terms keep no relative accuracy in every component."""
    actual, expected = actual.double(), expected.double()
    assert actual.isfinite().all()
    assert (actual - expected).norm() <= rtol * expected.norm() + 1e-12


# --- layout and lists -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sizes", SIZES)
def test_blocks_hold_every_atom_once(sizes):
    buffers = ReusableAtomBlocks(5.0, sizes, sum(sizes) + 2, 16, torch.device("cpu"))
    blocks = buffers.blocks
    atoms = blocks.atoms[blocks.atoms >= 0]
    assert atoms.tolist() == list(range(sum(sizes)))
    first, end = blocks.block_rows.repeat_interleave(4, 0)[blocks.atoms >= 0].T
    assert ((atoms >= first) & (atoms < end)).all()  # no block spans two structures
    assert blocks.structure_of_row.tolist() == [s for s, n in enumerate(sizes) for _ in range(n)] + [len(sizes) - 1] * 2


@pytest.mark.parametrize(
    "arguments", [(0.0, [3], 3, 16), (5.0, [3], 3, 0), (5.0, [3, 0], 3, 16), (5.0, [3], 2, 16), (math.inf, [3], 3, 16)]
)
def test_invalid_layouts_are_rejected(arguments):
    with pytest.raises(ValueError):
        ReusableAtomBlocks(*arguments, torch.device("cpu"))


def test_tables_of_another_size_are_rejected():
    """The kernels index with fixed sizes and would read past the end."""
    from aimnet.kernels.mlp_blocks_wp import update_charges

    blocks = ReusableAtomBlocks(5.0, [3], 3, 3, torch.device("cpu")).blocks
    for out in (torch.zeros(3, 260), torch.zeros(3, 250), torch.zeros(4, 258), torch.zeros(3, 258).double()):
        with pytest.raises(ValueError, match="expected float32"):
            update_charges(out, torch.zeros(3, 256), None, torch.zeros(1), blocks)
    with pytest.raises(ValueError, match="one total charge"):
        update_charges(torch.zeros(3, 258), torch.zeros(3, 256), None, torch.zeros(2), blocks)


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("sizes", [*SIZES, LARGE])
def test_lists_hold_every_pair_within_the_cutoff_once(device, sizes, padded):
    coord, numbers = (t.to(device) for t in _structures(sizes, padded))
    blocks = _blocks(coord, numbers, sizes, padded)
    entries = blocks.entries.view(-1, blocks.capacity)
    listed = torch.arange(blocks.capacity, device=device) < blocks.counts[:, None]
    block, place = listed.nonzero(as_tuple=True)
    entry = entries[block, place].long()
    neighbor, bits = entry & ((1 << 28) - 1), entry >> 28
    pairs = [
        torch.stack((blocks.atoms.view(-1, 4)[block, i], neighbor), 1)[(bits >> i & 1).bool()].long() for i in range(4)
    ]
    found = torch.cat(pairs)
    system = torch.arange(len(sizes), device=device).repeat_interleave(torch.tensor(sizes, device=device))
    near = (coord[:-1, None] - coord[None, :-1]).square().sum(-1) < 25.0
    near &= (system[:, None] == system) & (numbers[:-1, None] > 0) & (numbers[:-1] > 0)
    near.fill_diagonal_(False)
    assert len(found) == near.sum()
    assert near[found[:, 0], found[:, 1]].all()
    assert len(found.unique(dim=0)) == len(found)


def test_counts_report_an_overflow(device):
    coord, numbers = (t.to(device) for t in _structures([131]))
    buffers = ReusableAtomBlocks(5.0, [131], 132, 3, device)
    buffers.fill(coord, numbers)
    expected = _blocks(coord, numbers, [131]).counts
    assert torch.equal(buffers.counts, expected) and buffers.counts.max() > 3
    with pytest.raises(TypeError, match="float32"):
        buffers.fill(coord.double(), numbers)
    with pytest.raises(ValueError, match="layout"):
        buffers.fill(coord[1:], numbers[1:])


# --- kernels against the canonical modules in float64 -----------------------------------------------------------------


@pytest.mark.parametrize("charges", [False, True])
@pytest.mark.parametrize(("sizes", "padded"), [(SIZES[2], False), (SIZES[2], True), (SIZES[3], False)])
def test_network_input_and_gradients(device, sizes, padded, charges):
    from aimnet.kernels.conv_sv_blocks_wp import block_network_input, supports_convolutions

    torch.manual_seed(0)
    aev = AEVSV().to(device)
    conv_a, conv_q = (
        ConvSV(16, n, d2, ncomb_v=12).to(device).requires_grad_(False) for n, d2 in ((16, True), (1, False))
    )
    assert supports_convolutions(conv_a, conv_q, aev)
    coord, numbers = (t.to(device) for t in _structures(sizes, padded))
    a = torch.randn((len(coord), 256), device=device) * (numbers > 0)[:, None]
    q = torch.randn(len(coord), device=device) * (numbers > 0)
    leaves = [t.clone().requires_grad_() for t in ((coord, a, q) if charges else (coord, a))]
    basis = torch.cat((aev.eta_s.view(1), aev.rc_s.view(1), aev.shifts_s)).cpu()
    weights = (conv_a.agh, conv_a.agh.permute(1, 2, 0).contiguous(), conv_q.agh)
    blocks = _blocks(coord, numbers, sizes, padded)

    def network_input(coord, a, q=None):
        return block_network_input(coord, a, q, blocks, basis, *weights)

    out = network_input(*leaves)
    seed = torch.randn_like(out)
    grads = torch.autograd.grad(out, leaves, seed)
    assert not out[numbers == 0].any()
    for leaf, grad in zip(leaves, grads, strict=True):  # the only input that requires a gradient
        alone = network_input(*(t if t is leaf else t.detach() for t in leaves))
        assert torch.equal(torch.autograd.grad(alone, leaf, seed)[0], grad)

    for module in (aev, conv_a, conv_q):
        module.double()
    for rows, data in _each(sizes, coord, numbers):
        inputs = [t[rows].double()[None].requires_grad_() for t in ((coord, a, q) if charges else (coord, a))]
        data["coord"] = inputs[0]
        data = aev(data)
        parts = [inputs[1], conv_a(data, inputs[1].unflatten(-1, (16, 16)))]
        if charges:
            parts += [inputs[2][..., None], conv_q(data, inputs[2][..., None])]
        expected = torch.cat(parts, -1)[0]
        _close(out[rows], expected)
        for grad, reference in zip(grads, torch.autograd.grad(expected, inputs, seed[rows].double()), strict=True):
            _close(grad[rows], reference[0])


@pytest.mark.parametrize("cutoff", [None, 4.6])
@pytest.mark.parametrize(("sizes", "padded"), [(SIZES[2], False), (SIZES[2], True), (LARGE, False)])
def test_pair_energy_of_charges(device, sizes, padded, cutoff):
    from aimnet.kernels.coulomb_blocks_wp import pair_energy

    coord, numbers = (t.to(device) for t in _structures(sizes, padded))
    charges = torch.randn(len(coord), device=device) * (numbers > 0)
    x, q = coord.clone().requires_grad_(), charges.clone().requires_grad_()
    rc = None if cutoff is None else torch.tensor(cutoff, device=device)
    energy = pair_energy(x, q, _blocks(coord, numbers, sizes, padded), rc)
    grads = torch.autograd.grad((energy * torch.arange(1.0, len(sizes) + 1, device=device)).sum(), (x, q))
    for k, (rows, data) in enumerate(_each(sizes, coord, numbers)):
        data["coord"].requires_grad_()
        data["charges"] = charges[rows].double()[None].requires_grad_()
        data["d_ij"], _ = ops.calc_distances(data)
        if cutoff is None:
            module = LRCoulomb(subtract_sr=False)
            reference = module(data)["e_h"]
        else:
            module = SRCoulomb(rc=cutoff).to(device, torch.float64)
            reference = -module({**data, "energy": torch.zeros(1, device=device, dtype=torch.float64)})["energy"]
        reference = reference / module._factor
        assert abs(energy[k] - reference[0]) <= 1e-6 * charges[rows].double().square().sum() + 1e-12
        if len(rows) > 1:
            expected = torch.autograd.grad((k + 1) * reference.sum(), (data["coord"], data["charges"]))
            for grad, wanted in zip(grads, expected, strict=True):
                _close(grad[rows], wanted[0])


@pytest.mark.parametrize(("cutoff", "switched"), [(15.0, True), (6.0, True), (math.inf, False), (math.inf, True)])
@pytest.mark.parametrize("padded", [False, True])
def test_dispersion_energy_and_forces(device, padded, cutoff, switched):
    from aimnet.kernels.dftd3_blocks_wp import dftd3_energy_forces, supports_tables

    sizes = SIZES[2]
    # As beside full Coulomb: coordination numbers also count the pairs beyond the range of the switching function.
    all_pairs = cutoff == math.inf and switched
    module = DFTD3(s8=0.3908, a1=0.566, a2=3.128, cutoff=6.0 if all_pairs else min(cutoff, 15.0)).to(device)
    module.s6 = 0.8
    if not switched:
        module.smoothing_on = module.smoothing_off = 1.0e3
    assert supports_tables(module.c6ab, module.cn_ref)
    coord, numbers = (t.to(device) for t in _structures(sizes, padded))
    tables = {"rcov": module.rcov, "r4r2": module.r4r2, "c6": module.c6ab, "cn_ref": module.cn_ref}
    options = {name: getattr(module, name) for name in ("s6", "s8", "a1", "a2", "smoothing_on", "smoothing_off")}
    blocks = _blocks(coord, numbers, sizes, padded)
    energy, forces = dftd3_energy_forces(coord, blocks, cutoff, **tables, **options)
    alone, none = dftd3_energy_forces(coord, blocks, cutoff, **tables, **options, forces=False)
    assert torch.equal(energy, alone) and none is None
    assert not forces[numbers == 0].any()
    module.double()
    for k, (rows, data) in enumerate(_each(sizes, coord, numbers)):
        data = _with_all_pairs(data) if all_pairs else data
        data["coord"].requires_grad_()
        reference = module(data, hessian=True)["energy"]
        assert abs(energy[k] - reference[0]) <= 1e-6 * len(rows)
        if len(rows) > 1:
            expected = -torch.autograd.grad(reference.sum(), data["coord"])[0].view(-1, 3)[: len(rows)]
            # The module, unlike the kernels, drops reference weights below exp(-12).
            torch.testing.assert_close(forces[rows].double(), expected, atol=1e-5, rtol=0)


def test_dispersion_tables_must_separate():
    from aimnet.kernels.dftd3_blocks_wp import supports_tables

    module = DFTD3(s8=0.3908, a1=0.566, a2=3.128)
    assert supports_tables(module.c6ab, module.cn_ref)
    missing = module.c6ab.clone()
    missing[6, 1, 1, 0] = missing[1, 6, 0, 1] = 0.0  # one reference pair of carbon and hydrogen
    assert not supports_tables(missing, module.cn_ref)
    assert not supports_tables(module.c6ab.double(), module.cn_ref)
    assert not supports_tables(module.c6ab, module.cn_ref.double())


def test_dispersion_tables_must_be_reciprocal():
    from aimnet.kernels.dftd3_blocks_wp import supports_tables

    module = DFTD3(s8=0.3908, a1=0.566, a2=3.128)
    c6 = module.c6ab.clone()
    c6[6, 1, 1, 0] *= 2  # Preserve the nonzero pattern but break C6(i, j, p, q) = C6(j, i, q, p).
    assert not supports_tables(c6, module.cn_ref)
    c6[1, 6, 0, 1] = c6[6, 1, 1, 0]
    assert supports_tables(c6, module.cn_ref)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, cuda])])
@pytest.mark.parametrize("layers", [2, 3])
def test_perceptron(device, layers):
    from aimnet.kernels.mlp_blocks_wp import gelu_mlp, supports_mlp

    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(40, 70), nn.GELU(), nn.Linear(70, 258))[:layers].to(device).requires_grad_(False)
    assert supports_mlp(mlp)
    assert not supports_mlp(nn.Sequential(nn.Linear(4, 4), nn.GELU("tanh"), nn.Linear(4, 4)))
    assert not supports_mlp(nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 4)))
    numbers = _structures([9], padded=True)[1].to(device)
    blocks = ReusableAtomBlocks(5.0, [9], 10, 9, numbers.device, True).blocks._replace(numbers=numbers)
    x = torch.randn((10, 40), device=device, requires_grad=True)
    wide = x.detach().double().requires_grad_()
    out, reference = gelu_mlp(mlp, x, blocks), mlp.double()(wide) * (numbers > 0)[:, None]
    seed = torch.randn_like(out)
    _close(out, reference)
    _close(*(torch.autograd.grad(y, z, seed.to(y))[0] for y, z in ((out, x), (reference, wide))))


def test_charge_update(device):
    from aimnet.kernels.mlp_blocks_wp import update_charges

    torch.manual_seed(0)
    sizes = SIZES[2]
    coord, numbers = (t.to(device) for t in _structures(sizes, padded=True))
    blocks, real = _blocks(coord, numbers, sizes, True), numbers > 0
    out, a = (torch.randn((len(coord), n), device=device) * real[:, None] for n in (258, 256))
    q, total = torch.randn(len(coord), device=device) * real, torch.tensor([0.0, 1.0, -2.0, 0.5], device=device)
    system = blocks.structure_of_row.long()
    for charges in (None, q):
        leaves = [t.clone().requires_grad_() for t in (out, a, *([] if charges is None else [charges]))]

        def updated(out, a, q=None):
            return update_charges(out, a, q, total, blocks)

        actual = updated(*leaves)
        wide = [t.detach().double().requires_grad_() for t in leaves]
        data = {"mol_idx": system, "nbmat": system[:, None], "charge": total}
        nbops.set_nb_mode(data)
        partial = wide[0][:, :1] + (0 if charges is None else wide[2][:, None])
        expected = (
            wide[1] + wide[0][:, 2:],
            ops.nse(total.double()[:, None], partial, wide[0][:, 1:2] ** 2, data)[:, 0],
        )
        seeds = [torch.randn_like(t) * (real[:, None] if t.ndim == 2 else real) for t in actual]
        for value, reference in zip(actual, expected, strict=True):
            _close(value, reference)
        grads = torch.autograd.grad(actual, leaves, seeds)
        for leaf, grad in zip(leaves, grads, strict=True):  # the only input that requires a gradient
            alone = updated(*(t if t is leaf else t.detach() for t in leaves))
            assert torch.equal(torch.autograd.grad(alone, leaf, seeds)[0], grad)
        for grad, reference in zip(
            grads, torch.autograd.grad(expected, wide, [s.double() for s in seeds]), strict=True
        ):
            _close(grad[real], reference[real])

# Ensembles: Mean and Disagreement of Several Models

Each released AIMNet2 family has four independently trained members. `AIMNet2EnsembleCalculator` evaluates several members on the same input. It returns their mean and the spread between them.

Use the spread to:

- flag geometries that may lie outside the training domain;
- choose structures for new reference calculations in active learning;
- decide which results to check with DFT.

A large spread is a warning sign. It is not an error bar; see [Limits](#limits).

## Quick Start

```python
from aimnet.calculators import AIMNet2EnsembleCalculator

ensemble = AIMNet2EnsembleCalculator("aimnet2")  # all four members

water = {
    "coord": [[0.000, 0.000, 0.119], [0.000, 0.763, -0.477], [0.000, -0.763, -0.477]],  # Å
    "numbers": [8, 1, 1],
    "charge": 0.0,
}
result = ensemble(water, forces=True)

print(result["energy"], result["energy_std"])  # mean and spread, eV
print(result["forces"])                        # mean, eV/Å
print(result["forces_std"])                    # one value per atom, eV/Å
print(result["max_force_std"])                 # largest forces_std, eV/Å
```

`ensemble(data, forces=..., stress=..., hessian=...)` takes the same input as [`AIMNet2Calculator`](../calculator.md). The mean outputs have the same keys, shapes and units as its results.

## Choosing the Members

A string stands for a whole family. It can be an alias without a member index (`"aimnet2"`, `"aimnet2-2025"`) or a family tag (`"wb97m-d3"`). `members` selects some of them by zero-based index:

```python
pair = AIMNet2EnsembleCalculator("aimnet2", members=[0, 2])
```

A name with a member index, such as `"aimnet2-wb97m-d3_2"`, is one model. As the only argument it raises `ValueError`. In a list, each entry is one member:

```python
pair = AIMNet2EnsembleCalculator(["aimnet2-wb97m-d3_0", "aimnet2-wb97m-d3_2"])
```

In a list, an alias without an index means member 0, as it does for `AIMNet2Calculator`.

Other keyword arguments, such as `nb_threshold`, go to every member. `ensemble.calculators` holds the member calculators. `ensemble.set_lrcoulomb_method(...)` changes the Coulomb method of all members.

### Your Own Model Files

List the files. This example uses two registry files from the local cache as a stand-in for your own:

```python
from aimnet.calculators.model_registry import get_model_path

paths = [get_model_path("aimnet2-wb97m-d3_0"), get_model_path("aimnet2-wb97m-d3_1")]
from_files = AIMNet2EnsembleCalculator(paths, allow_unknown_family=True)
```

Families can differ in reference method and energy scale. In a mix, `energy_std` would confuse the disagreement of the models with differences of method or training data, so members with different known families always raise `ValueError`. Most model files do not record their family, and then the check cannot be made. Pass `allow_unknown_family=True` only if you know that all files were trained on the same reference data. If you record `family` in the [model metadata](../model_format.md), you do not need the option.

### Hugging Face Repositories

A repository ID or a local directory in the same format stands for all members that its `config.json` declares. This needs the `hf` extra (`pip install "aimnet[hf]"`):

```python
from_hub = AIMNet2EnsembleCalculator("isayevlab/aimnet2-wb97m-d3", members=[0, 1])
```

All members are read from one revision.

The family comes from the `family`, `member_names` and `family_name` fields of `config.json`. For an `isayevlab` repository the repository name counts as well, and contradictory names raise `ValueError` (see [Model family](hugging_face.md#model-family)). If the family stays unknown, pass `allow_unknown_family=True`, as for your own files. The name of any other repository, or of a local directory, does not make the family known.

Some families have rules: `aimnet2-rxn` needs a dispersion correction and excludes charged systems. For `isayevlab` repositories the calculator applies these rules even if `config.json` does not record the family. For any other repository, and for local directories, it applies them only if `config.json` records the exact tag, `"family": "rxn"`. If instead `member_names`, `family_name` or an inexact tag such as `"aimnet2-rxn"` names a family with rules, `ValueError` is raised, also with `allow_unknown_family=True`. The same holds for the name of the repository or directory if `config.json` records no family at all. Only [names that the registry knows](hugging_face.md#model-family) are recognized.

A family without rules may be named by `member_names` or `family_name` alone. For example, a local copy of `isayevlab/aimnet2-pd` works without `allow_unknown_family=True`, but each member warns that `config.json` records no family, and `metadata["family"]` is `None`.

## Reading the Disagreement

All values are sample standard deviations: for `M` members, the sum of squared deviations from the mean is divided by `M - 1`.

| Key | Meaning | Shape | Unit |
| --- | --- | --- | --- |
| `energy_std` | Spread of the total energy | as `energy` | eV |
| `forces_std` | Per atom: square root of the variance summed over x, y and z | as `charges` | eV/Å |
| `max_force_std` | Largest `forces_std` in each structure | as `energy` | eV/Å |
| `charges_std` | Spread of the atomic charge | as `charges` | e |
| `spin_charges_std` | Spread of the spin charge, for spin-polarized models | as `spin_charges` | e |

`forces_std` and `max_force_std` are returned when `forces=True` or `hessian=True`.

- `max_force_std` points to a local problem, such as one unusual bond. `forces_std` shows which atom it is.
- `energy_std` refers to the total energy and usually grows with the size of the structure. Compare structures of different sizes per atom.
- The spread of an energy difference does not follow from two `energy_std` values, because the errors of one member are correlated. Compute the difference for each entry of `ensemble.calculators`, then its standard deviation.

### Flagging a Geometry

Here one O-H bond of water is stretched. The four geometries form one batch:

```python
import torch

oh = torch.tensor([0.96, 1.2, 1.6, 2.2])  # Å
coord = torch.zeros(4, 3, 3)
coord[:, 1, 0] = oh
coord[:, 2] = torch.tensor([-0.24, 0.93, 0.0])

scan = ensemble(
    {"coord": coord, "numbers": torch.tensor([[8, 1, 1]] * 4), "charge": torch.zeros(4)},
    forces=True,
)
threshold = 0.1  # eV/Å, for illustration only
for length, spread in zip(oh.tolist(), scan["max_force_std"].tolist()):
    print(f"{length:.2f} Å  {spread:.3f} eV/Å  {'check' if spread > threshold else 'ok'}")
```

Choose the threshold for your own system. A practical way is to look at the distribution of `max_force_std` over structures similar to ones you have validated against DFT.

## Batches

`energy_std` and `max_force_std` have one value per structure for every input layout. `forces_std` and `charges_std` have one value per atom, in the layout of the input:

| Input | `energy_std`, `max_force_std` | `forces_std`, `charges_std` |
| --- | --- | --- |
| One structure, `(N, 3)` | `(1,)` | `(N,)` |
| Dense batch, `(B, N, 3)` | `(B,)` | `(B, N)` |
| Zero-padded batch, `(B, N, 3)` | `(B,)` | `(B, N)`, zero at padding atoms |
| Flat batch with `mol_idx`, `(N, 3)` | `(B,)` | `(N,)` |

Water and hydroxide, first with `mol_idx` and then padded:

```python
flat = {
    "coord": torch.tensor(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0], [0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]
    ),
    "numbers": torch.tensor([8, 1, 1, 8, 1]),
    "mol_idx": torch.tensor([0, 0, 0, 1, 1]),
    "charge": torch.tensor([0.0, -1.0]),
}
result = ensemble(flat, forces=True)
print(result["max_force_std"].shape, result["forces_std"].shape)  # (2,) and (5,)

padded = {
    "coord": torch.stack([flat["coord"][:3], torch.cat([flat["coord"][3:], torch.zeros(1, 3)])]),
    "numbers": torch.tensor([[8, 1, 1], [8, 1, 0]]),
    "charge": torch.tensor([0.0, -1.0]),
}
result = ensemble(padded, forces=True)
print(result["max_force_std"].shape, result["forces_std"].shape)  # (2,) and (2, 3)
```

With `hessian=True`, a flat `mol_idx` batch returns lists with one entry per structure, as for a single calculator. This includes the disagreement.

## ASE

Build the ensemble first, then pass it to `AIMNet2ASE` (needs the `ase` extra):

```python
from ase.build import molecule
from ase.optimize import BFGS

from aimnet.calculators import AIMNet2ASE

atoms = molecule("CH3CH2OH")
atoms.calc = AIMNet2ASE(ensemble)
BFGS(atoms, logfile=None).run(fmax=0.05, steps=50)

energy = atoms.get_potential_energy()  # mean, eV
results = atoms.calc.results
print(results["energy_std"])           # float, eV
print(results["forces_std"])           # array (N,), eV/Å
print(results["max_force_std"])        # float, eV/Å
```

`AIMNet2ASE("aimnet2")` still means one model.

- With an ensemble, every ASE calculation computes forces, also when only the energy is requested. All three values therefore always belong to the same geometry.
- `calc.results` describes the last calculation. After you move atoms, ask for the energy or forces before you read it, or use `atoms.calc.get_property("max_force_std", atoms)`, which recalculates when needed.
- ASE trajectory and extended XYZ files do not store these three values. Save them yourself if you need them later.

Charges, dipole moment, stress, periodic cells and `get_hessian` work as with a single calculator and return means.

## Limits

**Meaning**

- The spread is not a calibrated error bar or a confidence interval. The members of a family learned from the same reference method and similar data, so they can agree and still be wrong.
- Errors of the reference method are not visible in it.
- With two to four members, the standard deviation is itself uncertain.

**Outputs**

- Stress and Hessian are averaged but have no standard deviation.
- Results are detached from the autograd graph. You cannot train through an ensemble or differentiate its outputs.
- `AIMNet2ASE` is the wrapper to use with an ensemble. `AIMNet2Pysis` returns the mean only and drops the disagreement. `AIMNet2TorchSim` accepts an ensemble and passes the `*_std` outputs through, but does not list them in its `implemented_properties`.

**Cost**

- `M` members take about `M` times the time of one evaluation, because they run one after another. All `M` models stay in memory.

**What raises an error**

- Fewer than two members, because there is no spread to measure.
- The same registry model, file, module or calculator listed twice, because it would lower the spread.
- Members of different or unknown families, as described [above](#your-own-model-files).
- A Hugging Face repository outside the `isayevlab` organization, or a local directory, whose name or `config.json` names a family with rules without recording it, as described [above](#hugging-face-repositories).
- Members that differ in device, elements, spin treatment, cutoffs, `nb_threshold`, Coulomb or dispersion settings. Their spread would mix model disagreement with different settings.
- A Hugging Face repository inside a list. Pass the repository as the only argument with `members=[...]`, or list calculators built with `ensemble_member=<index>`. Calculators from the `isayevlab` repositories know their family. If those from another repository report `family=None`, the list needs `allow_unknown_family=True`. Give all of them the same `revision`.
- Floating-point outputs other than the energy, charges, spin charges, forces, stress and Hessian, if you added them to `keys_out` of the members. For learned features such as `aim` a mean has no meaning, because each member has its own feature space. Read them from each entry of `ensemble.calculators`.
- `device` or other calculator options together with calculators that are already built.
- Members with [CUDA-graph replay](../cuda_graph.md), because it is not supported for ensembles yet. Build them with `cuda_graph=False`, which is the default.

**What is not detected**

- Calculators that you built separately from the same model. For example, `AIMNet2Calculator("aimnet2")` and `AIMNet2Calculator("aimnet2-wb97m-d3_0")` are the same model, but a calculator does not record its source. The same holds for two copies of one file. Such a duplicate lowers the spread without a warning. Pass names or paths instead of calculators where you can.
- Missing family rules in calculators that you built from a local directory, or from a repository outside the `isayevlab` organization, whose `config.json` records no family. Each calculator warns if the names suggest a registry family, but a list of them with `allow_unknown_family=True` is accepted even if the family needs a dispersion correction or excludes charged systems, as `aimnet2-rxn` does.

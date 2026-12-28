# Calculators

Calculator interfaces for molecular simulations using AIMNet2.

## AIMNet2Calculator

The core calculator for running AIMNet2 inference. It handles model loading, device management, and application of long-range interactions (Coulomb and Dispersion).

### Key Features

- **Format Support**: Loads both legacy `.jpt` models and new `.pt` format.
- **Long-Range Interactions**: Automatically attaches `LRCoulomb` and `DFTD3` modules based on model metadata.
- **Overrides**: `needs_coulomb` and `needs_dispersion` resolve effective
  long-range behavior after artifact validation. Explicit `False` values can
  disable external components for structurally valid custom artifacts.
- **Batching**: Automatically batches large molecules/systems based on `nb_threshold`.

::: aimnet.calculators.AIMNet2Calculator
    options:
      show_root_heading: true
      show_source: true

## AIMNet2EnsembleCalculator

Mean prediction and disagreement of several models on the same input. The [ensemble guide](../tutorials/ensembles.md) has examples and limits.

::: aimnet.calculators.AIMNet2EnsembleCalculator
    options:
      show_root_heading: true
      show_source: true
      docstring_style: numpy

## AIMNet2ASE

[ASE (Atomic Simulation Environment)](https://wiki.fysik.dtu.dk/ase/) calculator interface.

!!! note "Installation"

    Requires the `ase` extra: `pip install aimnet[ase]`

This calculator integrates with ASE's `Atoms` object, supporting energy, forces, stress, and dipole moment calculations. It operates in **eV** and **Angstrom**.

### Usage Example

```python
from ase.io import read
from aimnet.calculators import AIMNet2ASE

atoms = read("molecule.xyz")
atoms.calc = AIMNet2ASE("aimnet2")

print(atoms.get_potential_energy())
print(atoms.get_forces())
```

::: aimnet.calculators.aimnet2ase.AIMNet2ASE
    options:
      show_root_heading: true
      show_source: true
      docstring_style: numpy

## AIMNet2Pysis

[PySisyphus](https://pysisyphus.readthedocs.io/) calculator interface.

!!! note "Installation"

    Requires the `pysis` extra: `pip install aimnet[pysis]`

This interface adapts AIMNet2 for use with PySisyphus optimizers. It handles unit conversion automatically:

- **Input**: Converts Bohr coordinates (PySisyphus) to Angstrom (AIMNet2).
- **Output**: Converts eV and eV/Angstrom (AIMNet2) to Hartree and Hartree/Bohr (PySisyphus).
- **Hessian**: Converts eV/Angstrom^2 (AIMNet2) to Hartree/Bohr^2 (PySisyphus).

::: aimnet.calculators.aimnet2pysis.AIMNet2Pysis
    options:
      show_root_heading: true
      show_source: true

## AIMNet2TorchSim

[TorchSim](https://torchsim.github.io/torch-sim/) `ModelInterface` wrapper.

!!! note "Installation"

    Requires the `torchsim` extra and Python 3.12+: `pip install "aimnet[torchsim]"`. Add the `ase` extra for ASE-based input/output examples: `pip install "aimnet[torchsim,ase]"`. On Python 3.11, the base AIMNet package is supported but the TorchSim extra is not installed.

`AIMNet2TorchSim` wraps an `AIMNet2Calculator` as a `torch-sim-atomistic` model for static evaluation, geometry optimization, molecular dynamics, and autobatched workloads.

### Usage Example

```python
import ase.io
import torch_sim as ts

from aimnet.calculators import AIMNet2Calculator, AIMNet2TorchSim

atoms = ase.io.read("molecule.xyz")

base_calc = AIMNet2Calculator("aimnet2")
calc = AIMNet2TorchSim(base_calc)

results = ts.static(system=atoms, model=calc)
print(results[0]["potential_energy"], results[0]["forces"])
```

!!! note "Stress"

    By default `compute_stress=False`. Pass `compute_stress=True` when constructing `AIMNet2TorchSim` for NPT integrators and PBC cell relaxation.

!!! note "TorchSim extras"

    AIMNet partial charges are returned as both `charges` and `partial_charges` output fields. Set per-system `charge` and NSE `mult` through TorchSim system extras.

::: aimnet.calculators.aimnet2torchsim.AIMNet2TorchSim
    options:
      show_root_heading: true
      show_source: true

## Model Registry

Utilities for loading pre-trained models. Models are automatically downloaded from the remote repository to the local model cache (`AIMNET_CACHE_DIR` when set, otherwise `~/.cache/aimnet/`) upon first use.

Every registry download and cache hit is verified against its SHA-256 digest.
A corrupt cache hit triggers one verified atomic replacement attempt; persistent
acquisition failures propagate after the final path is revalidated. See
[Model cache recovery](../cli.md#model-cache-recovery).

Official wheels and source distributions currently bundle no model artifacts;
registry models are downloaded on demand.

Bare registry names and aliases take precedence over same-named implicit local
files or directories, preventing a local shadow from bypassing verification.
Use an explicit path such as `./aimnet2` or an absolute path when a local
artifact is intended.

Only direct local v2 artifacts and complete Hugging Face repositories accept
custom import settings. See
[Model YAML import policy](../model_format.md#model-yaml-import-policy) for
supported paths, modes, and security boundaries.

### CLI Command

You can clear the local model cache using the CLI:

```bash
aimnet clear_model_cache
```

::: aimnet.calculators.model_registry
    options:
      show_root_heading: true
      show_source: true

## Vibrational analysis

Harmonic frequency analysis of the dense Hessian returned by `AIMNet2Calculator.eval(data, hessian=True)`: mass-weighting, projection of rigid translations and rotations (five for a linear molecule, six otherwise), and conversion to wavenumbers with imaginary modes reported as negative values. Requires only numpy; ASE is not needed.

::: aimnet.calculators.vibrations
    options:
      show_root_heading: true
      show_source: true

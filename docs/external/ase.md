# ASE

**Status: supported (in-tree calculator).**

AIMNet2 ships an ASE `Calculator` implementation (`AIMNet2ASE`) that plugs directly into the standard ASE workflows: single-point energies, geometry optimization, vibrational analysis, MD, and NEB.

## Install

```bash
pip install "aimnet[ase]"
```

## Quick start

```python
from ase.build import molecule
from aimnet.calculators import AIMNet2ASE

atoms = molecule("H2O")
atoms.calc = AIMNet2ASE("aimnet2")           # registry alias
energy = atoms.get_potential_energy()        # eV
forces = atoms.get_forces()                  # eV/A
```

## Charge and multiplicity

`AIMNet2ASE` accepts `charge=` and `mult=` constructor arguments and also reads `atoms.info["charge"]` and `atoms.info["mult"]` (falling back to `atoms.info["spin"]`) on each call. `atoms.info` takes precedence over the constructor value.

```python
atoms.calc = AIMNet2ASE("aimnet2", charge=-1)
```

## Periodic systems

The calculator handles PBC automatically when `atoms.pbc` is set and the cell is non-zero. Use `atoms.get_stress()` to obtain the stress tensor for periodic systems.

See:

- [Single point](../tutorials/single_point.md)
- [Geometry optimization](../tutorials/geometry_optimization.md)
- [Molecular dynamics](../tutorials/molecular_dynamics.md)
- [Periodic systems](../tutorials/periodic_systems.md)
- [Calculator API reference](../calculator.md)

## Implemented properties

`energy`, `forces`, `free_energy`, `charges`, `stress`, `dipole`, plus `spin_charges` for NSE models. With an [ensemble](../tutorials/ensembles.md#ase) as the base calculator, also `energy_std`, `forces_std` and `max_force_std`.

The dipole moment is in e·Å, computed from the atomic charges. `dipole_moment`, the name used up to 0.2.6, still works in `calc.results` and `calc.get_property`. ASE does not define `dipole_moment`, `spin_charges` and the ensemble names, so `calc.export_properties()` and `atoms.get_properties([...])` leave them out; read them from `calc.results`.

## Model coverage

All AIMNet2 model families are accessible via `AIMNet2ASE("<name>")`: wb97m-d3, b97-3c, NSE (open-shell), rxn (reactive PES, no net charge), Pd. Pick the right family for the system -- see [Models / Selection Guide](../models/guide.md).

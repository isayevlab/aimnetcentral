import warnings
from typing import ClassVar, cast

import numpy as np
import torch

try:
    from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes  # type: ignore
except ImportError as exc:
    _ASE_IMPORT_ERROR: ImportError | None = exc

    class Calculator:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            self.results = {}

        def reset(self):
            self.results = {}

        def check_state(self, *args, **kwargs):
            return []

        def calculate(self, *args, **kwargs):
            return None

    class PropertyNotImplementedError(RuntimeError):  # type: ignore[no-redef]
        pass

    all_changes = []  # type: ignore[assignment]
else:
    _ASE_IMPORT_ERROR = None

from ._cuda_lock import cuda_work
from .calculator import AIMNet2Calculator
from .ensemble import AIMNet2EnsembleCalculator


class AIMNet2ASE(Calculator):
    """ASE calculator for AIMNet2 models.

    Parameters
    ----------
    base_calc : AIMNet2Calculator | AIMNet2EnsembleCalculator | str
        The calculator to wrap. A string is passed to
        ``AIMNet2Calculator`` and always means a single model. For the
        mean and the disagreement of several models, pass an
        ``AIMNet2EnsembleCalculator``.
    charge : float
        Net charge, unless ``atoms.info["charge"]`` is set.
    mult : float
        Spin multiplicity, unless ``atoms.info["mult"]`` or
        ``atoms.info["spin"]`` is set. Used by spin-polarized models only.
    validate_species : bool
        Check elements and net charge against the model metadata.

    Notes
    -----
    With an ensemble, every calculation also computes forces and stores the
    disagreement of the members in ``results``: ``energy_std`` (float, eV),
    ``forces_std`` (``(N,)`` array, eV/Angstrom) and ``max_force_std`` (float,
    eV/Angstrom). ``get_property`` accepts these names too. See
    ``AIMNet2EnsembleCalculator.eval`` for their definition.

    The dipole moment (e*Angstrom, from the atomic charges) is stored under
    ASE's name ``dipole``. ``dipole_moment`` is the older name for the same
    value and still works in ``results`` and ``get_property``. Entries whose
    names ASE does not define, such as ``dipole_moment``, ``spin_charges`` and
    ``energy_std``, are left out of ``export_properties``.
    """

    implemented_properties: ClassVar[list[str]] = [
        "energy",
        "forces",
        "free_energy",
        "charges",
        "stress",
        "dipole",
        "dipole_moment",  # older name of "dipole", kept for existing code
    ]

    def __init__(
        self,
        base_calc: AIMNet2Calculator | AIMNet2EnsembleCalculator | str = "aimnet2",
        charge=0,
        mult=1,
        validate_species: bool = True,
    ):
        if _ASE_IMPORT_ERROR is not None:
            raise ImportError(
                'AIMNet2ASE requires ASE. Install with `pip install "aimnet[ase]"` — or on conda: conda install -c conda-forge ase'
            ) from _ASE_IMPORT_ERROR

        super().__init__()
        if isinstance(base_calc, str):
            base_calc = AIMNet2Calculator(base_calc)
        self.base_calc = base_calc
        self.validate_species = validate_species
        self._is_ensemble = isinstance(base_calc, AIMNet2EnsembleCalculator)
        extra = ["spin_charges"] if self.base_calc.is_nse else []
        if self._is_ensemble:
            extra += ["energy_std", "forces_std", "max_force_std"]
        if extra:
            self.__dict__["implemented_properties"] = [*self.__class__.implemented_properties, *extra]
        self.reset()
        self.charge = charge
        self.mult = mult
        self.update_tensors()
        if hasattr(self.base_calc, "implemented_species"):
            species = self.base_calc.implemented_species
        else:  # a wrapper with the attributes of a calculator but without this property
            metadata = getattr(cast(AIMNet2Calculator, self.base_calc).model, "_metadata", None)
            species = (metadata or {}).get("implemented_species") or None
        self.implemented_species = None if species is None else np.array(species, dtype=np.int64)

    def reset(self):
        super().reset()
        self._t_numbers = None
        self._t_charge = None
        self._t_mult = None

    def set_atoms(self, atoms):
        if self.implemented_species is not None and not np.isin(atoms.numbers, self.implemented_species).all():
            raise ValueError("Some species are not implemented in the AIMNet2Calculator")
        self.reset()
        self.atoms = atoms

    def check_state(self, atoms, tol=1e-15):
        state = super().check_state(atoms, tol=tol)
        if (not state) and getattr(self, "atoms", None) is not None:
            # Check for specific keys in info that affect the calculation
            old_info = getattr(self.atoms, "info", {})
            new_info = getattr(atoms, "info", {})

            # Check charge
            if old_info.get("charge") != new_info.get("charge"):
                state.append("info")

            # Check spin/multiplicity (NSE models only)
            elif self.base_calc.is_nse:
                old_spin = old_info.get("spin", old_info.get("mult"))
                new_spin = new_info.get("spin", new_info.get("mult"))
                if old_spin != new_spin:
                    state.append("info")
        return state

    def set_charge(self, charge):
        self.charge = charge
        self._t_charge = None
        self.results = {}
        self.update_tensors()

    def set_mult(self, mult):
        self.mult = mult
        self._t_mult = None
        self.results = {}
        self.update_tensors()

    def _update_charge_spin_from_info(self, atoms=None):
        if atoms is None:
            atoms = getattr(self, "atoms", None)
        if atoms is None:
            return
        info = getattr(atoms, "info", {})

        # Order of precedence for charge:
        # 1. atoms.info['charge']
        # 2. calculator.charge (passed to constructor or set_charge)
        charge = info.get("charge")
        if charge is not None and charge != self.charge:
            self.charge = charge
            self._t_charge = None

        if self.base_calc.is_nse:
            # Support both "mult" (AIMNet2 style) and "spin" (MACE style)
            # Both represent multiplicity (2S+1)
            mult = info.get("mult", info.get("spin"))
            if mult is not None and mult != self.mult:
                self.mult = mult
                self._t_mult = None

    def update_tensors(self, atoms=None):
        with cuda_work(self.base_calc.device):
            if atoms is None:
                atoms = getattr(self, "atoms", None)
            if atoms is not None:
                new_numbers = torch.as_tensor(atoms.numbers, dtype=torch.int64, device=self.base_calc.device)
                if (
                    self._t_numbers is None
                    or self._t_numbers.shape != new_numbers.shape
                    or not torch.equal(self._t_numbers, new_numbers)
                ):
                    self._t_numbers = new_numbers
            if self._t_charge is None:
                self._t_charge = torch.tensor(self.charge, dtype=torch.float32, device=self.base_calc.device)
            if self._t_mult is None:
                self._t_mult = torch.tensor(self.mult, dtype=torch.float32, device=self.base_calc.device)

    def export_properties(self):
        """Return the results that ASE defines, as an ``ase.outputs.Properties``.

        ``Properties`` rejects names that ASE does not know and a stress that is
        not in Voigt form. ``results`` keeps the other entries and the
        ``(3, 3)`` stress.
        """
        from ase.outputs import Properties, all_outputs
        from ase.stress import full_3x3_to_voigt_6_stress

        results = {name: value for name, value in self.results.items() if name in all_outputs}
        if np.shape(results.get("stress")) == (3, 3):
            results["stress"] = full_3x3_to_voigt_6_stress(results["stress"])
        return Properties(results)

    def get_spin_charges(self, atoms=None):
        if not self.base_calc.is_nse:
            raise PropertyNotImplementedError("spin_charges is not available. Use an NSE model (e.g. 'aimnet2nse').")
        if atoms is None and getattr(self, "atoms", None) is None:
            raise PropertyNotImplementedError(
                "get_spin_charges() requires an attached Atoms object or an explicit argument."
            )
        return self.get_property("spin_charges", atoms)

    def get_hessian(self, atoms=None):
        """Return Cartesian Hessian as a (3N, 3N) ndarray in eV/Å^2.

        Designed for use as ``Sella(atoms, hessian_function=atoms.calc.get_hessian)``.
        Computed via the original eager AIMNet2 module, including when the
        calculator's inference forward is compiled. Cost scales as O(3N)
        backward passes per call. Batched or multi-molecule input is not
        supported.

        This method intentionally bypasses the standard ASE
        ``Calculator.calculate(properties=['hessian'])`` flow and ``self.results``
        cache. The Sella callback contract is ``(atoms) -> ndarray``, so a direct
        method is the simplest match. ``"hessian"`` is therefore not advertised in
        ``implemented_properties``; if that ever changes, the two paths must be
        reconciled.

        When called with an explicit ``atoms`` argument that differs from
        ``self.atoms``, the passed ``atoms.info`` is consulted for charge/mult
        precedence (and the calculator's stored ``self.charge``/``self.mult`` may
        be updated as a side effect, mirroring the ``calculate()`` behavior).
        """
        if atoms is None:
            atoms = getattr(self, "atoms", None)
            if atoms is None:
                raise PropertyNotImplementedError(
                    "get_hessian() requires an attached Atoms object or an explicit argument."
                )
        if atoms.pbc.any():
            raise PropertyNotImplementedError(
                "Hessian for periodic systems is not supported by AIMNet2ASE.get_hessian(). "
                "For periodic transition states, use pysisyphus dimer or climbing-image NEB."
            )
        if len(atoms) > 100:
            warnings.warn(
                f"Computing AIMNet2 Hessian for {len(atoms)} atoms; "
                "the forces+hessian path retains a much larger autograd graph than forces alone "
                "(peak GPU memory is roughly 5-10x a forces-only call). Risk of OOM on smaller GPUs.",
                stacklevel=2,
            )

        self._update_charge_spin_from_info(atoms)
        with cuda_work(self.base_calc.device):
            self.update_tensors(atoms)

            # Pass coord as 2D (N, 3) — not batched — so mol_flatten takes the
            # ndim==2 path and calculate_hessian sees the expected (N+1, 3) coord
            # after padding. Batching (unsqueeze(0)) triggers the ndim==3 path
            # which may skip flattening when N < nb_threshold on GPU, causing
            # calculate_hessian to produce an incorrect (N, 3, 1, 3) shape.
            coord = torch.tensor(atoms.positions, dtype=self.base_calc.keys_in["coord"], device=self.base_calc.device)
            _in = {
                "coord": coord,
                "numbers": self._t_numbers,
                "charge": self._t_charge,
                "mult": self._t_mult,
            }

        results = self.base_calc(
            _in,
            forces=True,
            hessian=True,
            validate_species=self.validate_species,
        )
        with cuda_work(self.base_calc.device):
            H = results["hessian"].detach()  # (N, 3, N, 3)
            N = H.shape[0]
            return H.reshape(N * 3, N * 3).cpu().numpy()

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        if properties is None:
            properties = ["energy"]
        if system_changes:
            # ASE clears old results in get_property, but not in calculate_properties (atoms.get_properties).
            self.results = {}
        super().calculate(atoms, properties, system_changes)
        self._update_charge_spin_from_info()
        with cuda_work(self.base_calc.device):
            self.update_tensors()

            cell = self.atoms.cell.array if self.atoms.cell is not None and self.atoms.pbc.any() else None

            _in = {
                "coord": torch.tensor(self.atoms.positions, dtype=torch.float32, device=self.base_calc.device),
                "numbers": self._t_numbers,
                "charge": self._t_charge,
                "mult": self._t_mult,
            }

            _unsqueezed = False
            if cell is not None:
                _in["cell"] = cell
                _in["pbc"] = self.atoms.pbc
            else:
                for k, v in _in.items():
                    _in[k] = v.unsqueeze(0)
                _unsqueezed = True

        # The force disagreement is part of every ensemble result, so an ensemble always computes forces.
        forces = "forces" in properties or self._is_ensemble
        results = self.base_calc(
            _in,
            forces=forces,
            stress="stress" in properties,
            validate_species=self.validate_species,
        )

        with cuda_work(self.base_calc.device):
            for k, v in results.items():
                if _unsqueezed:
                    v = v.squeeze(0)
                results[k] = v.detach().cpu().numpy()  # type: ignore

        self.results["energy"] = results["energy"].item()
        self.results["charges"] = results["charges"]
        dipole = np.sum(results["charges"][:, np.newaxis] * self.atoms.positions, axis=0)
        self.results["dipole"] = self.results["dipole_moment"] = dipole

        if forces:
            self.results["forces"] = results["forces"]
        if "stress" in properties:
            self.results["stress"] = results["stress"]
        if "spin_charges" in results:
            self.results["spin_charges"] = results["spin_charges"]
        if self._is_ensemble:
            self.results["energy_std"] = results["energy_std"].item()
            self.results["forces_std"] = results["forces_std"]
            self.results["max_force_std"] = results["max_force_std"].item()

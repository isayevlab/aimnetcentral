"""Mean prediction and disagreement of several AIMNet2 models on the same input."""

import dataclasses
import math
import operator
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import torch
from torch import Tensor, nn

from ._cuda_lock import cuda_work
from .calculator import AIMNet2Calculator
from .model_registry import FamilyPolicy, get_cache_dir, get_family_policy, load_model_registry
from .resolve import ModelSource, classify_model_source

_REQUIRES_TWO = "An ensemble needs at least two members to measure disagreement"
# Outputs that have the same meaning in every member. Learned features, such as "aim", do not.
_AVERAGED = ("energy", "charges", "spin_charges", "forces", "hessian", "stress")
# Outputs whose disagreement is the sample standard deviation of each element.
_ELEMENTWISE_STD = ("energy", "charges", "spin_charges")
_EMBEDDED_LR_CLASSES = frozenset({"LRCoulomb", "SRCoulomb", "DFTD3", "D3TS"})
_EMBEDDED_LR_ATTRIBUTES = (
    "key_in",
    "key_out",
    "method",
    "rc",
    "envelope",
    "subtract_sr",
    "dsf_alpha",
    "dsf_rc",
    "ewald_accuracy",
    "s6",
    "s8",
    "a1",
    "a2",
    "smoothing_on",
    "smoothing_off",
)


class _Member(NamedTuple):
    """One member before its calculator is built."""

    model: str | nn.Module | AIMNet2Calculator
    label: str  # how error messages name it
    identity: tuple[Any, ...]  # equal for two members that are the same model
    family: str | None = None  # known from the source alone
    options: Mapping[str, Any] = MappingProxyType({})  # calculator arguments of this member only
    mentioned_families: tuple[str, ...] = ()  # registry families that the source names in any way


class AIMNet2EnsembleCalculator:
    """Evaluate several AIMNet2 models on the same input and report the mean and the disagreement.

    Parameters
    ----------
    models : str | Sequence[str | nn.Module | AIMNet2Calculator]
        A string stands for a whole ensemble:

        - A registry family: a family tag (``"wb97m-d3"``) or an alias without
          a member index (``"aimnet2"``, ``"aimnet2-wb97m"``,
          ``"aimnet2_2025"``).
        - A Hugging Face repo id, or a local directory in the same format. All
          members are read from the revision found when the ensemble is built.

        A name with a member index is one model and raises ``ValueError``.
        This means a key under ``models:`` in the registry
        (``"aimnet2-wb97m-d3_2"``) or an alias ending in the same index as its
        key (``"aimnet2_wb97m_d3_2"``).

        A sequence lists the members one by one: registry names or aliases,
        ``.pt``/``.jpt`` files, ``nn.Module`` objects, or existing
        ``AIMNet2Calculator`` objects. As in a single calculator, an alias
        without a member index means member 0 here. Hugging Face repos are not
        accepted in a sequence.
    members : Sequence[int] | None
        Zero-based indices of the members to use from a registry family or a
        Hugging Face ensemble. The default is all members. Not accepted with a
        sequence.
    device : str | None
        Device for all members, chosen as in ``AIMNet2Calculator`` when None.
    allow_unknown_family : bool
        Accept members whose family is not known. Families can differ in
        reference method and energy scale, and mixing them would confuse the
        disagreement of the models with differences of method or training
        data. The reference energies stored in the models cannot tell families
        apart, because they are fitted separately for each member. Unknown
        members are therefore refused by default. Pass True only if you know
        that all members were trained on the same reference data. Members of
        different known families are always refused, and so is a local
        directory or a Hugging Face repo outside the ``isayevlab``
        organization whose name or config names a family with rules of its
        own (such as ``rxn``) without recording it as ``family``. Default is False.
    **calculator_kwargs
        Passed to every ``AIMNet2Calculator`` that is built here, for example
        ``nb_threshold`` or ``revision``. Neither these nor ``device`` are
        accepted when a member is already a calculator.

    Notes
    -----
    **Outputs.** The energy, charges, spin charges, forces, stress, and
    Hessian are returned as the mean over the members, in the layout of a
    single calculator. Other floating-point outputs, which a member returns
    only if its ``keys_out`` was extended, raise ``ValueError``: the
    calculator cannot tell whether their mean has a meaning, and for learned
    features such as ``"aim"`` it has none, because each member has its own
    feature space. Read them from each entry of ``calculators``. In addition
    to the means, for ``B`` structures with ``N`` atoms:

    - ``energy_std``: ``(B,)``, eV.
    - ``charges_std``, and ``spin_charges_std`` for spin-polarized models:
      ``(N,)`` or ``(B, N)``, e.
    - ``forces_std``: ``(N,)`` or ``(B, N)``, eV/Angstrom, with forces or a
      Hessian.
    - ``max_force_std``: ``(B,)``, eV/Angstrom, with forces or a Hessian.

    These are sample standard deviations (``M - 1`` in the denominator for
    ``M`` members); ``eval`` defines each one. Stress and Hessian have none.
    They indicate disagreement and are not calibrated errors.

    **Compatibility.** At least two different members are needed. They must
    share the family, the device, the elements, the closed-shell or
    spin-polarized type, and the cutoff, neighbor-list, Coulomb, and
    dispersion settings; otherwise ``ValueError`` is raised. Settings that can
    change later are checked again in every call. Use
    ``set_lrcoulomb_method`` to change the Coulomb method of all members.
    Calculators built separately from the same model are not recognized as
    duplicates, and they lower the disagreement.

    **CUDA graphs.** CUDA-graph replay is not supported for ensembles yet.
    A member with replay enabled raises ``ValueError``; build the members with
    ``cuda_graph=False``, which is the default.

    **Cost.** ``M`` members take ``M`` evaluations, one after another, and
    ``M`` models stay in memory.

    **Autograd.** Results are detached, so an ensemble cannot be used for
    training. Forces, stress, and Hessian are computed inside each member.
    """

    def __init__(
        self,
        models: str | Sequence[str | nn.Module | AIMNet2Calculator],
        *,
        members: Sequence[int] | None = None,
        device: str | None = None,
        allow_unknown_family: bool = False,
        **calculator_kwargs: Any,
    ):
        if "ensemble_member" in calculator_kwargs:
            raise ValueError("ensemble_member selects a single model; use members=[...] to choose ensemble members.")
        if isinstance(models, str):
            specs = _expand_source(classify_model_source(models), members, calculator_kwargs)
        else:
            if isinstance(models, (nn.Module, AIMNet2Calculator)):
                raise TypeError(f"models is a single {type(models).__name__}; pass a list of at least two members.")
            if isinstance(models, bytes) or not isinstance(models, Sequence):
                raise TypeError(f"models must be a string or a sequence of members, not {type(models).__name__}.")
            if members is not None:
                raise ValueError(
                    "members selects from a registry family or a Hugging Face ensemble; "
                    "with a sequence, list only the members you want."
                )
            specs = [_describe(model, index) for index, model in enumerate(models)]
            built = [spec.label for spec in specs if isinstance(spec.model, AIMNet2Calculator)]
            ignored = [*(["device"] if device is not None else []), *calculator_kwargs]
            if built and ignored:
                raise ValueError(
                    f"{', '.join(ignored)} cannot be applied to {built[0]}, which is already built. "
                    "Set these options when creating that calculator and leave them out here."
                )
        if len(specs) < 2:
            raise ValueError(f"{_REQUIRES_TWO}; got {len(specs)}.")
        labels = [spec.label for spec in specs]
        _check_distinct(labels, [spec.identity for spec in specs])
        # Refuse a known mismatch before loading or downloading anything.
        _check_families(labels, [spec.family for spec in specs], allow_unknown=True)

        self._labels = labels
        self._calculators = tuple(
            spec.model
            if isinstance(spec.model, AIMNet2Calculator)
            else AIMNet2Calculator(spec.model, device=device, **{**calculator_kwargs, **spec.options})
            for spec in specs
        )

        self._check_no_cuda_graphs()
        families = [_built_family(calc, spec) for calc, spec in zip(self._calculators, specs, strict=True)]
        # The members of a Hugging Face ensemble share one config.json; for other sources a custom tag is a family.
        custom_tag = _recorded_family(self._calculators[0]) if specs[0].identity[0] == "hf" else None
        _check_families(labels, families, allow_unknown=allow_unknown_family, custom_tag=custom_tag)
        self._species = self._common_species(allow_unknown=allow_unknown_family)
        self._check_same(_fixed_settings)
        self._check_same(_adjustable_settings)

    @property
    def calculators(self) -> tuple[AIMNet2Calculator, ...]:
        """The member calculators, in order (read-only)."""
        return self._calculators

    @property
    def device(self) -> str:
        """Device of all members."""
        return self._calculators[0].device

    @property
    def is_nse(self) -> bool:
        """Whether the members are spin-polarized models that return ``spin_charges``."""
        return self._calculators[0].is_nse

    @property
    def metadata(self) -> Mapping[str, Any] | None:
        """Read-only metadata entries that are equal in all members, or None if a member has no metadata."""
        first, *others = (calc.metadata for calc in self._calculators)
        if first is None or any(other is None for other in others):
            return None
        return MappingProxyType({
            key: value
            for key, value in first.items()
            if all(other is not None and key in other and other[key] == value for other in others)
        })

    @property
    def implemented_species(self) -> tuple[int, ...] | None:
        """Atomic numbers the members support, ascending, or None if no member declares them."""
        return self._species

    @property
    def keys_in(self) -> dict[str, torch.dtype]:
        """Required input keys and their dtypes."""
        return self._calculators[0].keys_in

    @property
    def keys_in_optional(self) -> dict[str, torch.dtype]:
        """Optional input keys and their dtypes."""
        return self._calculators[0].keys_in_optional

    @property
    def keys_out(self) -> list[str]:
        """Output keys of the members, without the disagreement keys added here."""
        return self._calculators[0].keys_out

    @property
    def atom_feature_keys(self) -> list[str]:
        """Keys of per-atom inputs and outputs of the members."""
        return self._calculators[0].atom_feature_keys

    @property
    def cutoff(self) -> float:
        """Short-range cutoff in Angstrom."""
        return self._calculators[0].cutoff

    @property
    def cutoff_lr(self) -> float | None:
        """Long-range cutoff in Angstrom, or None; see ``AIMNet2Calculator``."""
        return self._calculators[0].cutoff_lr

    @property
    def nb_threshold(self) -> int:
        """Largest structure evaluated on the dense layout."""
        return self._calculators[0].nb_threshold

    @property
    def has_external_coulomb(self) -> bool:
        """Whether the members have an external Coulomb module."""
        return self._calculators[0].has_external_coulomb

    @property
    def has_external_dftd3(self) -> bool:
        """Whether the members have an external DFT-D3 module."""
        return self._calculators[0].has_external_dftd3

    @property
    def coulomb_method(self) -> str | None:
        """Coulomb method of the members; see ``AIMNet2Calculator.coulomb_method``."""
        return self._calculators[0].coulomb_method

    @property
    def coulomb_cutoff(self) -> float | None:
        """Coulomb cutoff of the members; see ``AIMNet2Calculator.coulomb_cutoff``."""
        return self._calculators[0].coulomb_cutoff

    @property
    def dftd3_cutoff(self) -> float:
        """DFT-D3 cutoff of the members in Angstrom."""
        return self._calculators[0].dftd3_cutoff

    def set_lrcoulomb_method(
        self,
        method: Literal["simple", "dsf", "ewald", "pme"],
        cutoff: float = 15.0,
        dsf_alpha: float = 0.2,
        ewald_accuracy: float = 1e-6,
    ) -> None:
        """Set the long-range Coulomb method of every member.

        See ``AIMNet2Calculator.set_lrcoulomb_method`` for the arguments.
        """
        for calc in self._calculators:
            calc.set_lrcoulomb_method(method, cutoff=cutoff, dsf_alpha=dsf_alpha, ewald_accuracy=ewald_accuracy)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.eval(*args, **kwargs)

    def eval(
        self,
        data: dict[str, Any],
        forces: bool = False,
        stress: bool = False,
        hessian: bool = False,
        *,
        validate_species: bool = True,
    ) -> dict[str, Any]:
        """Evaluate all members on ``data`` and combine their results.

        The input and the layout of the outputs are those of
        ``AIMNet2Calculator.eval``, including zeros at padding atoms and
        per-structure lists for the Hessians of a ``mol_idx`` input. Energy,
        charges, spin charges, forces, stress, and Hessian are means over the
        members. Any other floating-point output raises ``ValueError``.
        Outputs that are not floating-point must be equal in all members.

        The disagreement is given as sample standard deviations (the sum of
        squared deviations is divided by ``M - 1`` for ``M`` members):

        - ``energy_std``: per structure, shaped like ``energy``, in eV.
        - ``charges_std``, and ``spin_charges_std`` for spin-polarized models:
          per atom, in e.
        - ``forces_std``: per atom, the square root of the variance summed over
          x, y and z, in eV/Angstrom.
        - ``max_force_std``: the largest ``forces_std`` in each structure,
          shaped like ``energy`` for every input layout, in eV/Angstrom.

        Stress and Hessian have no standard deviation. ``*_std`` outputs of the
        members themselves are dropped.

        The results are detached: they carry no autograd graph, also when an
        input requires gradients or the members were built with ``train=True``.
        """
        self._check_no_cuda_graphs()
        self._check_same(_adjustable_settings)
        with cuda_work(self.device):
            results = [
                _run_member(
                    calc, data, forces=forces, stress=stress, hessian=hessian, validate_species=validate_species
                )
                for calc in self._calculators
            ]
            requested = [key for key, on in (("forces", forces), ("stress", stress), ("hessian", hessian)) if on]
            self._check_outputs(results, requested)

            out: dict[str, Any] = {}
            spread: dict[str, Any] = {}
            for key in results[0]:
                values = [result[key] for result in results]
                out[key] = self._combine(key, values, _mean)
                if key in _ELEMENTWISE_STD:
                    spread[f"{key}_std"] = self._combine(key, values, _std)
                elif key == "forces":
                    spread["forces_std"] = self._combine(key, values, _vector_std)
            if "forces_std" in spread:
                mol_idx = data.get("mol_idx")
                if "energy" in out:
                    shape: Any = _shape(out["energy"])
                else:  # not in keys_out of the members
                    shape = _energy_shape(spread["forces_std"], mol_idx, hessian=hessian)
                spread["max_force_std"] = _max_per_structure(spread["forces_std"], shape, mol_idx)
            return {**out, **spread}

    def _check_no_cuda_graphs(self) -> None:
        """Raise when a member replays CUDA graphs.

        Clearing or evicting the graphs of one calculator can stop the process
        with a fatal CUDA error while another calculator holds graphs too.
        """
        enabled = [
            label
            for label, calc in zip(self._labels, self._calculators, strict=True)
            if getattr(calc, "_cuda_graph", None) is not None
        ]
        if enabled:
            raise ValueError(
                f"CUDA-graph replay is not supported for ensembles yet, but it is enabled for {', '.join(enabled)}. "
                "Build the members with cuda_graph=False."
            )

    def _check_outputs(self, results: list[dict[str, Any]], requested: list[str]) -> None:
        for key in dict.fromkeys([*requested, *(key for result in results for key in result)]):
            missing = [label for label, result in zip(self._labels, results, strict=True) if key not in result]
            if missing:
                raise ValueError(
                    f"Output '{key}' is missing from {', '.join(missing)}. All members must return the same outputs."
                )

    def _combine(self, key: str, values: list[Any], reduce: Callable[[list[Tensor]], Tensor]) -> Any:
        """Apply ``reduce`` over the members, structure by structure when the output is a list."""
        first = values[0]
        if all(isinstance(value, list) for value in values):
            if len({len(value) for value in values}) == 1:
                return [self._combine(key, list(entry), reduce) for entry in zip(*values, strict=True)]
        elif all(isinstance(value, Tensor) and value.shape == first.shape for value in values):
            if all(value.is_floating_point() for value in values):
                if key not in _AVERAGED:
                    raise ValueError(
                        f"Output '{key}' cannot be averaged: only {', '.join(_AVERAGED)} are known to have the same "
                        f"meaning in every member. Remove '{key}' from keys_out of the members, or evaluate each "
                        "entry of ensemble.calculators."
                    )
                return reduce(values)
            if all(torch.equal(first, value) for value in values):
                return first
        elif not any(isinstance(value, (Tensor, list)) for value in values) and all(value == first for value in values):
            return first
        raise ValueError(f"Members disagree on the shape or on the non-floating values of output '{key}'.")

    def _check_same(self, settings: Callable[[AIMNet2Calculator], dict[str, Any]]) -> None:
        """Raise when a setting of any member differs from the first member's."""
        reference = settings(self._calculators[0])
        for label, calc in zip(self._labels[1:], self._calculators[1:], strict=True):
            for name, value in settings(calc).items():
                if not _equal(reference[name], value):
                    raise ValueError(
                        f"Ensemble members must share their settings, but {name} is {reference[name]!r} for "
                        f"{self._labels[0]} and {value!r} for {label}. Give all members the same value; for the "
                        "Coulomb method and its parameters, call set_lrcoulomb_method() on the ensemble."
                    )

    def _common_species(self, *, allow_unknown: bool) -> tuple[int, ...] | None:
        declared = [calc.implemented_species for calc in self._calculators]
        known = [species for species in declared if species is not None]
        if not known:
            return None
        for label, species in zip(self._labels, declared, strict=True):
            if species is None and allow_unknown:
                continue
            if species != known[0]:
                found = "no implemented_species" if species is None else f"implemented_species {list(species)}"
                raise ValueError(
                    f"Ensemble members must support the same elements: {label} declares {found}, "
                    f"but another member declares {list(known[0])}."
                )
        return known[0]


def _describe(model: Any, index: int) -> _Member:
    """Describe one entry of a sequence of members."""
    if isinstance(model, (nn.Module, AIMNet2Calculator)):
        # A calculator is identified by the module it wraps, so that listing both counts as a duplicate here,
        # before building a calculator puts the module in inference mode.
        module = model.model if isinstance(model, AIMNet2Calculator) else model
        return _Member(model, f"member {index} ({type(model).__name__})", ("module", id(module)))
    if not isinstance(model, str):
        raise TypeError(
            f"Member {index} is a {type(model).__name__}; expected a registry name, a model file path (str), "
            "an nn.Module, or an AIMNet2Calculator."
        )
    source = classify_model_source(model)
    label = f"member {index} ('{model}')"
    if source.registry_name is not None:
        return _registry_member(source.registry_name, label, source.family)
    if source.kind == "local_file":
        return _Member(model, label, ("file", os.path.realpath(model)))
    if source.kind == "registry_family":
        raise ValueError(
            f"Member {index} is the family tag '{model}', which names several models. "
            f"Pass models='{model}' for the whole family, or list its members by name."
        )
    if source.kind in ("hf_repo", "local_directory"):
        missing = (
            "there is no local file or directory of this name, so it is read as " if source.kind == "hf_repo" else ""
        )
        raise ValueError(
            f"Member {index} is '{model}': {missing}a Hugging Face repo or directory, which can hold several models. "
            f"Pass models='{model}' with members=[...], or list calculators built with ensemble_member=<index>; "
            "these need allow_unknown_family=True when their metadata do not name a family."
        )
    raise ValueError(f"Member {index}: '{model}' is neither a registry model nor an existing file.")


def _registry_member(name: str, label: str, family: str | None) -> _Member:
    # The cached file identifies the model, so that listing it by path as well counts as a duplicate.
    path = os.path.join(get_cache_dir(), load_model_registry()["models"][name]["file"])
    return _Member(name, label, ("file", os.path.realpath(path)), family)


def _expand_source(
    source: ModelSource, members: Sequence[int] | None, calculator_kwargs: Mapping[str, Any]
) -> list[_Member]:
    """List the members that a single string stands for."""
    if source.kind == "registry_family":
        names = get_family_policy(source.family).members
        indices = _select(members, len(names), source.name)
        return [_registry_member(names[i], f"member '{names[i]}'", source.family) for i in indices]
    if source.kind in ("hf_repo", "local_directory"):
        from .hf_hub import read_hf_ensemble_info

        try:
            info = read_hf_ensemble_info(
                source.name, revision=calculator_kwargs.get("revision"), token=calculator_kwargs.get("token")
            )
        except FileNotFoundError as error:
            if not get_family_policy(source.name).members:
                raise
            raise FileNotFoundError(
                f"{error}. '{source.name}' is also a registry family, but the local directory of that name takes "
                f"precedence. Pass models='{_family_alias(source.name)}' for the registry family, or run from another "
                "directory."
            ) from None
        indices = _select(members, info.n_members, source.name)
        return [
            _Member(
                source.name,
                f"member {i} of '{source.name}'",
                ("hf", source.name, i),
                info.family,
                {"ensemble_member": i, "revision": info.revision},
                info.mentioned_families,
            )
            for i in indices
        ]
    if source.kind == "registry_member":
        raise ValueError(
            f"'{source.name}' names a single model. Pass a list to choose the members yourself, "
            f"or models='{source.family}' for all members of its family."
        )
    if source.kind == "local_file":
        if not os.path.exists(source.name):
            raise ValueError(f"'{source.name}' does not exist.")
        raise ValueError(f"'{source.name}' is a single model file. {_REQUIRES_TWO}; pass a list of files.")
    raise ValueError(
        f"'{source.name}' is not a registry family, a Hugging Face repo id, or a local directory. "
        f"Registry families: {', '.join(load_model_registry()['families'])}."
    )


def _family_alias(family: str) -> str:
    """An alias for all members of a registry family; unlike the bare tag, no local path can hide it."""
    sources = map(classify_model_source, load_model_registry()["aliases"])
    return next(source.name for source in sources if source.kind == "registry_family" and source.family == family)


def _select(members: Sequence[int] | None, count: int | None, source: str) -> list[int]:
    """Validate the requested member indices; ``count`` is None when the source does not declare it."""
    if members is None:
        if count is None:
            raise ValueError(
                f"config.json in '{source}' declares neither 'member_names' nor 'ensemble_size'; "
                "pass members=[...] to choose the members."
            )
        return list(range(count))
    if isinstance(members, (str, bytes)) or not isinstance(members, Iterable):
        raise TypeError("members must be a sequence of integers, for example [0, 2].")
    indices: list[int] = []
    for member in members:
        if isinstance(member, bool) or (isinstance(member, Tensor) and member.dtype == torch.bool):
            raise TypeError(f"members must contain integers, not {member!r}.")
        try:
            index = operator.index(member)
        except TypeError:
            raise TypeError(f"members must contain integers, not {member!r}.") from None
        if index < 0 or (count is not None and index >= count):
            limit = "" if count is None else f"; valid indices are 0 to {count - 1}"
            raise ValueError(f"Member index {index} is out of range for '{source}'{limit}.")
        indices.append(index)
    return indices


def _check_distinct(labels: list[str], identities: list[tuple[Any, ...]]) -> None:
    seen: dict[tuple[Any, ...], str] = {}
    for label, identity in zip(labels, identities, strict=True):
        if identity in seen:
            raise ValueError(
                f"Duplicate ensemble members: {seen[identity]} and {label} are the same model, "
                "which would hide part of the disagreement."
            )
        seen[identity] = label


def _check_families(
    labels: list[str], families: list[str | None], *, allow_unknown: bool, custom_tag: str | None = None
) -> None:
    """Refuse members of different families, and of unknown ones; ``custom_tag`` is what a repository recorded."""
    known = {family: label for label, family in zip(labels, families, strict=True) if family is not None}
    if len(known) > 1:
        found = ", ".join(f"{label} is {family}" for family, label in known.items())
        raise ValueError(f"Ensemble members must belong to one family, because energy scales differ: {found}.")
    if allow_unknown:
        return
    unknown = [label for label, family in zip(labels, families, strict=True) if family is None]
    if unknown and custom_tag:
        raise ValueError(
            f"The model family of {', '.join(unknown)} is unknown: config.json records '{custom_tag}', which is not a "
            f"registry family ({', '.join(load_model_registry()['families'])}). Pass allow_unknown_family=True to "
            "accept it if you know that all members were trained on the same reference data."
        )
    if unknown:
        raise ValueError(
            f"The model family of {', '.join(unknown)} is unknown, so the energy scales of the members may differ. "
            "Record 'family' in the model metadata, or pass allow_unknown_family=True if you know that all members "
            "were trained on the same reference data."
        )


def _recorded_family(calc: AIMNet2Calculator) -> str | None:
    return (calc.metadata or {}).get("family") or None


def _built_family(calc: AIMNet2Calculator, spec: _Member) -> str | None:
    """Family of a built member, after checking that the member follows the rules of that family."""
    recorded = _recorded_family(calc)
    # The calculator applies the rules of a family only if the metadata record its exact tag, which the loader adds
    # for the repositories of the official organization.
    for family in spec.mentioned_families:
        policy = dataclasses.replace(get_family_policy(family), family=None, members=())
        if family != recorded and policy != FamilyPolicy():
            raise ValueError(
                f"The repository name or config.json for {spec.label} names the family '{family}' but does not record the "
                "rules of that family (dispersion correction, charge support), so its results may be wrong. "
                f"Pass models='{family}' to load the family from the registry, or use a revision of the repository "
                f"whose config.json records 'family': '{family}'. If the models belong to another family, record that "
                "one in config.json instead."
            )
    if spec.identity[0] == "hf" and get_family_policy(recorded).family is None:
        recorded = None  # a tag that only this repository uses says nothing about the energy scale
    return recorded or spec.family


def _fixed_settings(calc: AIMNet2Calculator) -> dict[str, Any]:
    """Settings that calculators do not change after construction; some need a device read."""
    coulomb = calc.external_coulomb
    return {
        "device": str(torch.empty(0, device=calc.device).device),  # resolves "cuda" to an index
        "is_nse": calc.is_nse,
        "the external Coulomb short-range part (rc, envelope, subtract_sr)": (
            None if coulomb is None else (float(coulomb.rc), coulomb.envelope, coulomb.subtract_sr)
        ),
        "the set of long-range modules inside the model": _embedded_long_range(calc.model),
    }


def _adjustable_settings(calc: AIMNet2Calculator) -> dict[str, Any]:
    """Settings a user can change on a member at any time; reading them does not touch the device."""
    settings: dict[str, Any] = {
        "cutoff": calc.cutoff,
        "nb_threshold": calc.nb_threshold,
        "coulomb_method": calc.coulomb_method,
        # Without an external Coulomb module coulomb_method is None, but this one still acts on periodic input.
        "the method of set_lrcoulomb_method()": calc._coulomb_method,
        "coulomb_cutoff": calc.coulomb_cutoff,
        "dftd3_cutoff": calc.dftd3_cutoff,
        "cutoff_lr": calc.cutoff_lr,
        "dsf_alpha": None,
        "dsf_rc": None,
        "ewald_accuracy": None,
        "DFT-D3 parameters (s6, s8, a1, a2)": None,
        "DFT-D3 smoothing range": None,
    }
    coulomb, dispersion = calc.external_coulomb, calc.external_dftd3
    if coulomb is not None and coulomb.method == "dsf":
        settings["dsf_alpha"] = coulomb.dsf_alpha
        # The radius in the energy; coulomb_cutoff is that of the neighbor list. The setters keep the two equal.
        settings["dsf_rc"] = coulomb.dsf_rc
    if coulomb is not None and coulomb.method in ("ewald", "pme"):
        settings["ewald_accuracy"] = coulomb.ewald_accuracy
    if dispersion is not None:
        settings["DFT-D3 parameters (s6, s8, a1, a2)"] = (dispersion.s6, dispersion.s8, dispersion.a1, dispersion.a2)
        settings["DFT-D3 smoothing range"] = (dispersion.smoothing_on, dispersion.smoothing_off)
    return settings


def _embedded_long_range(model: nn.Module) -> tuple[Any, ...]:
    """Class and scalar settings of every Coulomb and dispersion module in the model tree."""
    found = []
    for module in model.modules():
        scripted = getattr(module, "original_name", None)  # class name kept by TorchScript
        names = {scripted} if isinstance(scripted, str) else {cls.__name__ for cls in type(module).__mro__}
        for name in names & _EMBEDDED_LR_CLASSES:
            values = []
            for attribute in _EMBEDDED_LR_ATTRIBUTES:
                value = getattr(module, attribute, None)
                values.append(value.item() if isinstance(value, Tensor) and value.numel() == 1 else value)
            found.append((name, *values))
    return tuple(found)


def _equal(a: Any, b: Any) -> bool:
    """Equality that ignores the float32 rounding of values stored in model files."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(map(_equal, a, b))
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6)
    return bool(a == b)


def _run_member(calc: AIMNet2Calculator, data: dict[str, Any], **request: bool) -> dict[str, Any]:
    """Evaluate one member and drop its autograd graph before the next member runs."""
    result = calc.eval(dict(data), **request)
    return {key: _detach(value) for key, value in result.items() if not key.endswith("_std")}


def _detach(value: Any) -> Any:
    if isinstance(value, list):
        return [_detach(entry) for entry in value]
    return value.detach() if isinstance(value, Tensor) else value


def _offsets(values: list[Tensor]) -> Tensor:
    """Members minus the first one: total energies are large compared with the disagreement."""
    return torch.stack([value - values[0] for value in values])


def _mean(values: list[Tensor]) -> Tensor:
    return values[0] + _offsets(values).mean(dim=0)


def _variance(values: list[Tensor]) -> Tensor:
    offsets = _offsets(values)
    # Not Tensor.var, which warns when a structure has no atoms.
    return (offsets - offsets.mean(dim=0)).square().sum(dim=0) / (len(values) - 1)


def _std(values: list[Tensor]) -> Tensor:
    return _variance(values).sqrt()


def _vector_std(values: list[Tensor]) -> Tensor:
    return _variance(values).sum(dim=-1).sqrt()


def _shape(value: Any) -> Any:
    return [_shape(entry) for entry in value] if isinstance(value, list) else value.shape


def _energy_shape(forces_std: Any, mol_idx: Any, *, hessian: bool) -> Any:
    """The shape that ``energy`` has in the layout of ``forces_std``, or a list with one shape per structure."""
    if isinstance(forces_std, list):
        return [(1,)] * len(forces_std)
    if forces_std.ndim > 1:
        # A Hessian batch stacks the results of single structures, unless it has only one.
        n_structures = forces_std.shape[0]
        return (n_structures, 1) if hessian and n_structures > 1 else (n_structures,)
    return (1,) if mol_idx is None else (int(torch.as_tensor(mol_idx).max()) + 1,)


def _max_per_structure(forces_std: Any, shape: Any, mol_idx: Any) -> Any:
    """Largest per-atom value in each structure, in the given shape of ``energy``."""
    if isinstance(forces_std, list):  # one entry per structure
        return [_max_per_structure(*entry, None) for entry in zip(forces_std, shape, strict=True)]
    if forces_std.ndim > 1 or mol_idx is None:
        if not forces_std.shape[-1]:
            return forces_std.new_zeros(shape)
        return forces_std.amax(dim=-1).reshape(shape)
    index = torch.as_tensor(mol_idx, device=forces_std.device, dtype=torch.long)
    if index.shape[0] == forces_std.shape[0] + 1:
        index = index[:-1]  # the caller included the padding row that goes with an explicit nbmat
    if index.shape != forces_std.shape:
        raise ValueError(f"mol_idx has shape {tuple(index.shape)} for {forces_std.shape[0]} atoms.")
    # Structures without atoms keep the initial zero.
    return forces_std.new_zeros(math.prod(shape)).scatter_reduce(0, index, forces_std, "amax").reshape(shape)

"""Utility functions for model inspection and metadata extraction.

This module provides helper functions for:
- Recursive module traversal
- Extracting attributes from JIT-compiled models
- Detecting embedded Coulomb and dispersion modules
- Extracting D3 parameters and implemented species
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Collection, Iterator, Mapping
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn

from aimnet.modules import D3TS, AtomicShift, Dipole, LRCoulomb


def named_children_rec(module: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Recursively yield (name, child) for all descendants.

    Parameters
    ----------
    module : nn.Module
        The module to traverse.

    Yields
    ------
    tuple[str, nn.Module]
        Pairs of (name, child_module) for all descendants.
    """
    if isinstance(module, nn.Module):
        for name, child in module.named_children():
            yield name, child
            yield from named_children_rec(child)


def get_jit_attr(module: nn.Module, attr: str, default: float) -> float:
    """Extract attribute from JIT module, handling TorchScript constants.

    JIT models store scalar attributes as TorchScript constants which may
    need special handling to extract as Python floats.

    Parameters
    ----------
    module : nn.Module
        The module to extract the attribute from.
    attr : str
        The attribute name.
    default : float
        Default value if attribute is not found.

    Returns
    -------
    float
        The attribute value as a float.
    """
    val = None

    # Try direct attribute access first
    with contextlib.suppress(Exception):
        val = getattr(module, attr, None)

    # If that failed, try __getattr__ for TorchScript modules
    if val is None:
        with contextlib.suppress(AttributeError, RuntimeError):
            val = module.__getattr__(attr)

    # If still None, return default
    if val is None:
        return default

    # Convert tensor/number to float
    if isinstance(val, torch.Tensor):
        return float(val.item())
    elif isinstance(val, (int, float)):
        return float(val)

    return default


def has_dispersion(model: nn.Module) -> bool:
    """Check if model has any dispersion module embedded (DFTD3, D3BJ, or D3TS).

    .. deprecated::
        Use ``model.metadata`` instead. This function iterates through model
        children which is slow and unreliable for JIT models.

    All dispersion modules need nbmat_lr for neighbor calculations,
    regardless of whether they use tabulated (DFTD3/D3BJ) or learned (D3TS) parameters.

    Parameters
    ----------
    model : nn.Module
        The model to check.

    Returns
    -------
    bool
        True if any dispersion module is found.
    """
    import warnings

    warnings.warn(
        "has_dispersion() is deprecated. Use model._metadata instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return any(name in ("dftd3", "d3bj", "d3ts") for name, _ in named_children_rec(model))


DispersionKind = Literal["tabulated", "learned"]

# What an output of a class this package does not know stands for, by its name.
_DISPERSION_BY_NAME: dict[str, DispersionKind] = {"dftd3": "tabulated", "d3bj": "tabulated", "d3ts": "learned"}


def _class_name(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _spec_dispersion_kind(spec: object) -> DispersionKind | None:
    """Kind of dispersion that a YAML output describes, by its class path."""
    name = _class_name(str(spec.get("class"))) if isinstance(spec, Mapping) else ""
    if "D3TS" in name:
        return "learned"
    return "tabulated" if name in ("DFTD3", "D3BJ") else None


def _module_dispersion_kind(module: nn.Module) -> DispersionKind | None:
    """Kind of dispersion that a module computes, by its class or its reference data.

    The class name ``D3BJ`` was used for both kinds, so it does not count. Only
    a tabulated module holds the C6 reference table ``c6ab``; both kinds hold
    ``r4r2``. Legacy archives store these as buffers or as parameters.
    """
    name = str(getattr(module, "original_name", type(module).__name__))
    if "D3TS" in name:
        return "learned"
    if name == "DFTD3":
        return "tabulated"
    if hasattr(module, "c6ab"):
        return "tabulated"
    return "learned" if hasattr(module, "r4r2") else None


def classify_dispersion_outputs(outputs: object, source_model: nn.Module | None = None) -> dict[str, DispersionKind]:
    """Name every dispersion output of a model and say which kind it is.

    ``DFTD3`` (formerly ``D3BJ``) has tabulated parameters and is moved out of
    a converted model. ``D3TS`` uses parameters predicted by the network and
    must stay in it. Either may be called ``dftd3``, ``d3bj``, or anything else,
    so the class decides. The name decides only for a class that is neither.

    Parameters
    ----------
    outputs : object
        The ``outputs`` section of a model YAML.
    source_model : nn.Module, optional
        The model being converted. If given, only its modules are reported,
        including those that the YAML does not list.

    Returns
    -------
    dict
        ``{name: "tabulated" | "learned"}``

    Raises
    ------
    ValueError
        If a module and the YAML output of the same name are of different kinds.
    """
    specs: Mapping = outputs if isinstance(outputs, Mapping) else {}
    kinds: dict[str, DispersionKind] = {}
    if source_model is None:
        for name, spec in specs.items():
            kind = _spec_dispersion_kind(spec) or _DISPERSION_BY_NAME.get(name)
            if kind is not None:
                kinds[name] = kind
        return kinds

    for name, module in named_children_rec(source_model):
        found, stated = _module_dispersion_kind(module), _spec_dispersion_kind(specs.get(name))
        if found is not None and stated is not None and found != stated:
            raise ValueError(
                f"Output {name!r} is a {found} dispersion module in the model but a {stated} one in the YAML. "
                "DFTD3 is tabulated and D3TS is learned; the YAML must give the class that the model has."
            )
        kind = found or stated or _DISPERSION_BY_NAME.get(name)
        if kind is not None:
            kinds.setdefault(name, kind)
    return kinds


def classify_dispersion_weights(state_dict: Mapping[str, Tensor]) -> dict[str, DispersionKind]:
    """Like :func:`classify_dispersion_outputs`, from the reference data in a state dict."""
    kinds: dict[str, DispersionKind] = {}
    for key in state_dict:
        parts = key.split(".")
        if len(parts) == 3 and parts[0] == "outputs":
            if parts[2] == "c6ab":
                kinds[parts[1]] = "tabulated"
            elif parts[2] == "r4r2":
                kinds.setdefault(parts[1], "learned")
    return kinds


def has_externalizable_dftd3(model: nn.Module) -> bool:
    """Check if model has DFTD3/D3BJ that can be externalized.

    D3TS uses learned parameters from the NN and must stay embedded.
    Only DFTD3/D3BJ with tabulated parameters can be externalized.

    Parameters
    ----------
    model : nn.Module
        The model to check.

    Returns
    -------
    bool
        True if DFTD3 or D3BJ module is found.
    """
    return any(name in ("dftd3", "d3bj") for name, _ in named_children_rec(model))


def has_embedded_tabulated_dftd3(model: nn.Module) -> bool:
    """Check whether the model tree itself carries a tabulated DFT-D3 module.

    Tests the class, not the key a module happens to sit under. That is the
    opposite choice from :func:`has_externalizable_dftd3`, which asks "is there
    something at the dftd3/d3bj key" -- the right question for sizing a
    neighbor list, and the wrong one here: ``D3TS`` is commonly registered
    under ``d3bj`` and differentiates correctly, while a ``DFTD3`` under any
    other key is affected and invisible to a key test.

    A TorchScript model reports scripted submodules rather than ``DFTD3``
    instances, so this returns False for a legacy ``.jpt``. Such a model froze
    the pure-torch implementation, which has no first-order-only backward.
    """
    from aimnet.modules.lr import DFTD3

    return any(isinstance(module, DFTD3) for module in model.modules())


def has_d3ts(model: nn.Module) -> bool:
    """Check if model has D3TS module (learned dispersion parameters).

    D3TS uses learned parameters from the NN and must stay embedded. It is found
    by class under any name, and by the name ``d3ts`` in TorchScript models,
    whose submodules are not ``D3TS`` instances.

    Parameters
    ----------
    model : nn.Module
        The model to check.

    Returns
    -------
    bool
        True if D3TS module is found.
    """
    return any(
        name == "d3ts" or isinstance(module, D3TS) or getattr(module, "original_name", None) == "D3TS"
        for name, module in named_children_rec(model)
    )


def embedded_lrcoulomb_modules(model: nn.Module) -> list[nn.Module]:
    """Return all embedded ``LRCoulomb`` submodules (by class, TorchScript original_name, or key ``lrcoulomb``)."""
    return [
        module
        for name, module in named_children_rec(model)
        if name == "lrcoulomb" or isinstance(module, LRCoulomb) or getattr(module, "original_name", None) == "LRCoulomb"
    ]


def has_lrcoulomb(model: nn.Module) -> bool:
    """Check if model has an ``LRCoulomb`` module under the conventional ``lrcoulomb`` key.

    Kept name-based for ``split_lr_modules()`` / ``extract_coulomb_rc()`` compatibility;
    use :func:`embedded_lrcoulomb_modules` to detect embedded ``LRCoulomb`` submodules
    regardless of attribute name.

    Parameters
    ----------
    model : nn.Module
        The model to check.

    Returns
    -------
    bool
        True if an ``lrcoulomb`` child module is found.
    """
    return any(name == "lrcoulomb" for name, _ in named_children_rec(model))


def iter_lrcoulomb_mods(model: nn.Module) -> Iterator[nn.Module]:
    """Iterate over all LRCoulomb modules in the model.

    .. deprecated::
        Use ``model.metadata`` instead. This function iterates through model
        children which is slow and unreliable for JIT models.

    Parameters
    ----------
    model : nn.Module
        The model to search.

    Yields
    ------
    nn.Module
        Each LRCoulomb module found.
    """
    import warnings

    warnings.warn(
        "iter_lrcoulomb_mods() is deprecated. Use model._metadata instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    for name, module in named_children_rec(model):
        if name == "lrcoulomb":
            yield module


def extract_d3_params(model: nn.Module) -> dict[str, float] | None:
    """Extract D3 parameters from model's DFTD3/D3BJ module.

    Only extracts from DFTD3/D3BJ (tabulated params), not D3TS (learned params).
    Handles TorchScript constants which may be stored differently than
    regular Python attributes.

    Parameters
    ----------
    model : nn.Module
        The model to extract D3 parameters from.

    Returns
    -------
    dict or None
        Dictionary with s6, s8, a1, a2 parameters, or None if not found.
    """
    for name, module in named_children_rec(model):
        # By class first: D3TS is commonly registered under `d3bj`, and its damping
        # parameters belong to learned C6 coefficients.
        if (_module_dispersion_kind(module) or _DISPERSION_BY_NAME.get(name)) == "tabulated":
            return {
                "s8": get_jit_attr(module, "s8", 0.0),
                "a1": get_jit_attr(module, "a1", 0.0),
                "a2": get_jit_attr(module, "a2", 0.0),
                "s6": get_jit_attr(module, "s6", 1.0),
            }
    return None


def extract_coulomb_rc(model: nn.Module) -> float:
    """Extract Coulomb cutoff (rc) from model's LRCoulomb module.

    Parameters
    ----------
    model : nn.Module
        The model to extract the cutoff from.

    Returns
    -------
    float
        The Coulomb short-range cutoff value.

    Raises
    ------
    KeyError
        If LRCoulomb module is not found or rc attribute is missing.
    """
    for name, module in named_children_rec(model):
        if name == "lrcoulomb":
            rc = getattr(module, "rc", None)
            if rc is not None:
                return float(rc.item()) if hasattr(rc, "item") else float(rc)
            raise KeyError("LRCoulomb module found but 'rc' attribute is missing")
    raise KeyError("No LRCoulomb module found in model")


def extract_species(model: nn.Module) -> list[int]:
    """Extract implemented species from model's afv.weight (non-NaN entries).

    Checks afv.weight for non-NaN entries to determine which elements are implemented.

    Parameters
    ----------
    model : nn.Module
        The model to extract species from.

    Returns
    -------
    list[int]
        Sorted list of atomic numbers that are implemented in the model.
    """
    sd = model.state_dict()
    afv_weight = sd.get("afv.weight")
    if afv_weight is not None:
        species = []
        for i in range(1, afv_weight.shape[0]):
            # Element is implemented if its row is not all NaN
            if not torch.isnan(afv_weight[i]).all():
                species.append(i)
        return species
    return []


def has_d3ts_in_config(config: dict) -> bool:
    """Check if YAML config contains a D3TS module, whatever the output is called.

    Parameters
    ----------
    config : dict
        Model YAML configuration dictionary.

    Returns
    -------
    bool
        True if D3TS is in the outputs section.
    """
    outputs = (config.get("kwargs") or {}).get("outputs")
    return "learned" in classify_dispersion_outputs(outputs).values()


# --- State dict key validation ---


def validate_state_dict_keys(
    missing_keys: list[str],
    unexpected_keys: list[str],
    *,
    removed_outputs: Collection[str] = ("lrcoulomb", "dftd3", "d3bj"),
) -> tuple[list[str], list[str]]:
    """Filter out expected missing/unexpected keys during format migration.

    During v1→v2 model conversion, certain keys are expected to be missing
    (SRCoulomb added) or unexpected (LRCoulomb/DFTD3 removed). This function
    filters those out and returns only keys that indicate actual problems.

    Parameters
    ----------
    missing_keys : list[str]
        Keys missing from the state dict.
    unexpected_keys : list[str]
        Keys in the state dict that weren't expected.
    removed_outputs : Collection[str]
        Names of the outputs taken out of the model, whose weights may be left
        over. The default covers the usual names of long-range modules, for
        callers that do not know what was removed.

    Returns
    -------
    tuple[list[str], list[str]]
        (real_missing, real_unexpected) - keys that indicate actual problems.
    """
    # Prefixes for keys that are expected to be missing/unexpected
    EXPECTED_MISSING_PREFIXES = ("outputs.srcoulomb.",)
    EXPECTED_UNEXPECTED_PREFIXES = tuple(f"outputs.{name}." for name in removed_outputs)
    EXPECTED_UNEXPECTED_KEYS = {
        # Older artifacts may carry persistent mass buffers from dipole and
        # quadrupole heads even when those heads are absent from model_yaml.
        "outputs.dipole.mass",
        "outputs.quadrupole.mass",
    }

    def is_expected_missing(k: str) -> bool:
        return k.startswith(EXPECTED_MISSING_PREFIXES)

    def is_expected_unexpected(k: str) -> bool:
        return k in EXPECTED_UNEXPECTED_KEYS or k.startswith(EXPECTED_UNEXPECTED_PREFIXES)

    real_missing = [k for k in missing_keys if not is_expected_missing(k)]
    real_unexpected = [k for k in unexpected_keys if not is_expected_unexpected(k)]
    return real_missing, real_unexpected


def load_state_dict_checked(
    model: nn.Module,
    state_dict: Mapping[str, Tensor],
    *,
    source: str,
    unexpected: Literal["warn", "error"] = "warn",
) -> None:
    """Load model weights and fail on incomplete or policy-selected artifacts."""
    if unexpected not in {"warn", "error"}:
        raise ValueError(f"Invalid unexpected-key policy: {unexpected!r}.")

    load_result = model.load_state_dict(state_dict, strict=False)
    real_missing, real_unexpected = validate_state_dict_keys(load_result.missing_keys, load_result.unexpected_keys)
    if real_missing:
        raise RuntimeError(f"Missing model parameters in {source}: {real_missing}")
    if real_unexpected:
        message = f"Unexpected model parameters in {source}: {real_unexpected}"
        if unexpected == "error":
            raise RuntimeError(message)
        warnings.warn(message, UserWarning, stacklevel=2)


def convert_atomic_shifts_to_float64(model: nn.Module) -> None:
    """Prepare every serialized AtomicShift module before copying weights."""
    for module in model.modules():
        if isinstance(module, AtomicShift):
            module.double()


# --- YAML config manipulation ---

_DOUBLE_DISPERSION_MESSAGE = (
    "Model has both D3TS (learned) and DFTD3/D3BJ (tabulated) dispersion. "
    "D3TS uses learned parameters and must stay embedded, while DFTD3/D3BJ "
    "would be externalized. This configuration leads to double dispersion "
    "correction. Remove either D3TS or DFTD3/D3BJ from the model."
)


class LRSplit(NamedTuple):
    """A model config without its long-range modules, and what was taken out of it."""

    config: dict  # LR modules removed, SRCoulomb added
    coulomb_mode: str  # "sr_embedded" if LRCoulomb was present, else "none"
    needs_dispersion: bool  # True if DFTD3/D3BJ was present
    d3_params: dict[str, float] | None
    coulomb_sr_rc: float | None  # short-range Coulomb cutoff
    coulomb_sr_envelope: str  # "exp" or "cosine"
    disp_ptfile: str | None  # path to the DispParam ptfile, for loading its buffer
    # Outputs replaced by metadata. Only their weights may be left over.
    removed_outputs: frozenset[str] = frozenset()
    # Tabulated dispersion that a source state dict holds and the YAML does not
    # list. It is neither in the config nor in the metadata.
    unlisted_dispersion: frozenset[str] = frozenset()


def strip_lr_modules_from_yaml(
    config: dict,
    source: dict | nn.Module,
) -> tuple[dict, str, bool, dict[str, float] | None, float | None, str, str | None]:
    """Remove LRCoulomb and DFTD3 from YAML config, add SRCoulomb.

    Returns the first seven fields of :func:`split_lr_modules`, see there for
    the parameters and errors: ``(config, coulomb_mode, needs_dispersion,
    d3_params, coulomb_sr_rc, coulomb_sr_envelope, disp_ptfile)``.
    """
    return split_lr_modules(config, source)[:7]


def split_lr_modules(config: dict, source: dict | nn.Module) -> LRSplit:
    """Remove LRCoulomb and DFTD3 from YAML config, add SRCoulomb.

    This is the unified function for both export (from state dict) and
    convert (from JIT model) paths.

    Parameters
    ----------
    config : dict
        Model YAML configuration dictionary.
    source : dict | nn.Module
        Either a state dict (for export path) or a JIT model (for convert path).
        Used to extract metadata like Coulomb rc and D3 params.

    Returns
    -------
    LRSplit
        The modified config, the metadata, and the names of the removed outputs.

    Raises
    ------
    ValueError
        If model has both D3TS and DFTD3/D3BJ (double dispersion), or more
        than one DFTD3/D3BJ, whatever the outputs are called.
        If the source model has D3TS where the YAML has DFTD3/D3BJ, or the
        other way round.
        If LRCoulomb is present but rc cannot be determined.

    Notes
    -----
    SRCoulomb is added to outputs only when LRCoulomb was present in the
    original config. This ensures proper energy accounting when the
    calculator adds external LRCoulomb.
    """
    import copy

    config = copy.deepcopy(config)
    outputs = config.get("kwargs", {}).get("outputs", {})

    # Determine source type. Keep narrowed variables for mypy; bool flags do not
    # narrow a union across the rest of the function.
    source_model: nn.Module | None
    source_sd: dict | None
    if isinstance(source, nn.Module):
        source_model = source
        source_sd = None
    else:
        source_model = None
        source_sd = source

    # --- Detect Coulomb ---
    if source_model is not None:
        has_coulomb = has_lrcoulomb(source_model)
        coulomb_sr_rc = extract_coulomb_rc(source_model) if has_coulomb else None
        # Legacy models always used exp envelope
        coulomb_sr_envelope = "exp"
    else:
        assert source_sd is not None
        # State dict path - check YAML config first, then state dict
        has_coulomb_in_sd = any(k.startswith("outputs.lrcoulomb") for k in source_sd)
        if "lrcoulomb" in outputs:
            has_coulomb = True
            lrc_config = outputs["lrcoulomb"]
            lrc_kwargs = lrc_config.get("kwargs", {})
            rc_value = lrc_kwargs.get("rc")
            coulomb_sr_rc = float(rc_value) if rc_value is not None else None
            coulomb_sr_envelope = lrc_kwargs.get("envelope", "exp")
        elif has_coulomb_in_sd:
            has_coulomb = True
            rc_key = "outputs.lrcoulomb.rc"
            coulomb_sr_rc = float(source_sd[rc_key].item()) if rc_key in source_sd else None
            coulomb_sr_envelope = "exp"  # Cannot extract from state dict
        else:
            has_coulomb = False
            coulomb_sr_rc = None
            coulomb_sr_envelope = "exp"

    # Validate: if Coulomb is needed, rc must be determinable
    if has_coulomb and coulomb_sr_rc is None:
        raise ValueError(
            "Model requires Coulomb but 'rc' could not be determined from YAML config or source. "
            "Please specify 'rc' explicitly in the LRCoulomb config kwargs."
        )

    # --- Detect Dispersion ---
    # DFTD3/D3BJ is externalized; D3TS uses NN-predicted C6/alpha and stays embedded.
    dispersion = classify_dispersion_outputs(outputs, source_model)
    tabulated = [name for name, kind in dispersion.items() if kind == "tabulated"]
    needs_dispersion = bool(tabulated)
    if needs_dispersion and ("learned" in dispersion.values() or has_d3ts_in_config(config)):
        raise ValueError(_DOUBLE_DISPERSION_MESSAGE)
    if len(tabulated) > 1:
        # Only one set of D3 parameters is recorded, so the others would be dropped without a trace.
        raise ValueError(
            f"The model has {len(tabulated)} tabulated dispersion (DFTD3/D3BJ) outputs {tabulated}, "
            "but an exported or converted model records the parameters of one. Remove the others from the model."
        )

    d3_params: dict[str, float] | None = None
    if needs_dispersion:
        # The model itself first, then the YAML if it has no parameters to read
        if source_model is not None:
            d3_params = extract_d3_params(source_model)
        if d3_params is None or not any(d3_params[key] for key in ("s8", "a1", "a2")):
            d3_spec = outputs.get(tabulated[0])
            if d3_spec is not None:
                d3_kwargs = d3_spec.get("kwargs") or {}
                d3_params = {
                    "s8": d3_kwargs.get("s8", 0.0),
                    "a1": d3_kwargs.get("a1", 0.0),
                    "a2": d3_kwargs.get("a2", 0.0),
                    "s6": d3_kwargs.get("s6", 1.0),
                }

    # --- Rebuild outputs dict ---
    # LRCoulomb and DFTD3/D3BJ are added externally by the calculator. The YAML is
    # classified on its own here: it may list a DFTD3 that the source model lacks.
    yaml_dispersion = classify_dispersion_outputs(outputs)
    stripped = {name for name, kind in yaml_dispersion.items() if kind == "tabulated"}
    new_outputs = {key: value for key, value in outputs.items() if key != "lrcoulomb" and key not in stripped}

    # The weights of a removed output may be left over, unless the source holds a
    # learned module there: metadata does not replace that one.
    unlisted: set[str] = set()
    if source_model is not None:
        found = dispersion
        stripped.update(tabulated)  # with those that only the model has; their parameters are recorded
    else:
        found = classify_dispersion_weights(source_sd or {})
        unlisted = {name for name, kind in found.items() if kind == "tabulated" and name not in yaml_dispersion}
    removed = {name for name in stripped if found.get(name) != "learned"}
    if has_coulomb:
        removed.add("lrcoulomb")

    # Strip ptfile from DispParam configs but save the path
    # (raw training weights don't contain disp_param0 buffer, need to load from ptfile)
    disp_ptfile: str | None = None
    for _key, value in new_outputs.items():
        if isinstance(value, dict):
            module_class = value.get("class", "")
            if "DispParam" in module_class:
                kwargs = value.get("kwargs", {})
                if "ptfile" in kwargs:
                    disp_ptfile = kwargs.pop("ptfile")  # Save before removing

    # Add SRCoulomb if LRCoulomb was present
    if has_coulomb:
        new_outputs["srcoulomb"] = {
            "class": "aimnet.modules.SRCoulomb",
            "kwargs": {
                "rc": coulomb_sr_rc,
                "key_in": "charges",
                "key_out": "energy",
                "envelope": coulomb_sr_envelope,
            },
        }

    config["kwargs"]["outputs"] = new_outputs
    coulomb_mode = "sr_embedded" if has_coulomb else "none"

    return LRSplit(
        config=config,
        coulomb_mode=coulomb_mode,
        needs_dispersion=needs_dispersion,
        d3_params=d3_params,
        coulomb_sr_rc=coulomb_sr_rc,
        coulomb_sr_envelope=coulomb_sr_envelope if coulomb_sr_envelope else "exp",
        disp_ptfile=disp_ptfile,
        removed_outputs=frozenset(removed),
        unlisted_dispersion=frozenset(unlisted),
    )


# --- Unnamed outputs of legacy archives ---

# Output names that metadata detection and state-dict key filtering act on, with
# the classes they stand for. Checked in both directions for unnamed outputs:
# another class under one of these names would have its weights discarded as an
# expected long-range leftover, and one of these classes under another name
# would be missing from the metadata.
_RESERVED_OUTPUT_CLASSES = {
    "lrcoulomb": ("LRCoulomb",),
    "srcoulomb": ("SRCoulomb",),
    "dftd3": ("DFTD3", "D3TS"),
    "d3bj": ("DFTD3", "D3TS"),
    "d3ts": ("D3TS",),
}


def _output_class_name(path: str) -> str:
    """Last component of a class path; ``D3BJ`` is the former name of ``DFTD3``."""
    name = _class_name(path)
    return "DFTD3" if name == "D3BJ" else name


def _archived_output_class(module: nn.Module) -> str:
    """Class of an archived output in the terms of a YAML; an archived ``D3BJ`` may be a ``D3TS``."""
    name = str(module.original_name)
    if name == "D3BJ" and _module_dispersion_kind(module) == "learned":
        return "D3TS"
    return _output_class_name(name)


def _mismatched_keys(child: nn.Module, kwargs: Mapping) -> list[str]:
    """Data keys that the YAML states and the archive module contradicts."""
    return [
        key
        for key in ("key_in", "key_out")
        if key in kwargs and hasattr(child, key) and getattr(child, key) != kwargs[key]
    ]


def _hidden_keys(child: nn.Module, kwargs: Mapping) -> list[str]:
    """Data keys that the YAML states and the archive module does not expose."""
    return [key for key in ("key_in", "key_out") if key in kwargs and not hasattr(child, key)]


def _can_be_swapped(first: tuple[nn.Module, Mapping], second: tuple[nn.Module, Mapping]) -> bool:
    """Whether two outputs of one class would also pass the checks in each other's place.

    Outputs whose keys are all known do not count, even if the keys are equal:
    the order in the archive then settles what each one does.
    """
    (child_a, kwargs_a), (child_b, kwargs_b) = first, second
    if not (_hidden_keys(child_a, kwargs_a) or _hidden_keys(child_b, kwargs_b)):
        return False
    shapes_a, shapes_b = ({k: v.shape for k, v in child.state_dict().items()} for child in (child_a, child_b))
    return shapes_a == shapes_b and not _mismatched_keys(child_a, kwargs_b) and not _mismatched_keys(child_b, kwargs_a)


def _warn_unchecked_settings(settings: list[str]) -> None:
    if settings:
        warnings.warn(
            "The archive does not expose these settings, so they could not be checked against the YAML: "
            + ", ".join(settings),
            UserWarning,
            stacklevel=4,  # the caller of load_v1_model
        )


def _resolve_indexed_outputs(jit_model: nn.Module, config: dict) -> dict[str, tuple[str, nn.Module]] | None:
    """Match the unnamed outputs of a legacy archive to the named outputs of a YAML config.

    Archives built from a list of outputs store them as ``outputs.0``,
    ``outputs.1``, and so on. Each one is matched to the YAML output at the same
    position, and the match is accepted only if the two describe the same module.

    Parameters
    ----------
    jit_model : nn.Module
        The legacy TorchScript model.
    config : dict
        Model YAML configuration before long-range modules are stripped from it.

    Returns
    -------
    dict or None
        ``{index: (name, archive module)}`` in archive order, or None if the
        outputs of the archive are already named.

    Raises
    ------
    ValueError
        If the number of outputs differs, or if the class, ``key_in`` or
        ``key_out`` at any position differs, or if a name reserved for a
        long-range module does not go with its class. If the archive has both
        tabulated and learned dispersion, or outputs that it gives no means to
        tell apart.
    TypeError
        If the YAML outputs are not named either.
    """
    archive_outputs = getattr(jit_model, "outputs", None)
    if getattr(archive_outputs, "original_name", None) != "ModuleList":
        return None
    assert isinstance(archive_outputs, nn.Module)

    hint = "The YAML must list the same output modules as the archive, in the same order."
    yaml_outputs = config.get("kwargs", {}).get("outputs", {})
    if not isinstance(yaml_outputs, dict):
        raise TypeError("The YAML `outputs` must be a mapping of names to modules to convert a legacy archive.")

    children = list(archive_outputs.named_children())
    archive_classes = [_archived_output_class(child) for _, child in children]
    # Before the comparison with the YAML, because no YAML makes such an archive convertible.
    if {"DFTD3", "D3TS"} <= set(archive_classes):
        raise ValueError(_DOUBLE_DISPERSION_MESSAGE)
    if archive_classes.count("DFTD3") > 1:
        # Only one set of D3 parameters is recorded, so the others would be dropped without a trace.
        raise ValueError(
            f"The archive has {archive_classes.count('DFTD3')} tabulated dispersion (DFTD3/D3BJ) outputs, "
            "but a converted model records the parameters of one. Remove the others from the model."
        )
    if len(children) != len(yaml_outputs):
        raise ValueError(
            f"The archive has {len(children)} unnamed outputs {archive_classes}, "
            f"but the YAML has {len(yaml_outputs)}: {list(yaml_outputs)}. {hint}"
        )

    resolved: dict[str, tuple[str, nn.Module]] = {}
    seen: dict[str, tuple[str, tuple[nn.Module, Mapping]]] = {}
    problems: list[str] = []
    unchecked: list[str] = []
    for (index, child), archive_class, (name, spec) in zip(
        children, archive_classes, yaml_outputs.items(), strict=True
    ):
        resolved[index] = (name, child)
        where = f"output {index} (YAML name {name!r})"
        spec = spec if isinstance(spec, dict) else {}
        yaml_class = _output_class_name(str(spec.get("class")))
        if archive_class != yaml_class:
            problems.append(f"{where}: class is {archive_class} in the archive but {yaml_class} in the YAML")
            continue
        kwargs = spec.get("kwargs") or {}
        for key in _mismatched_keys(child, kwargs):
            problems.append(f"{where}: {key} is {getattr(child, key)!r} in the archive but {kwargs[key]!r} in the YAML")
        for other_index, (other_class, other) in seen.items():
            if other_class == archive_class and _can_be_swapped(other, (child, kwargs)):
                problems.append(
                    f"{where}: the archive does not tell this {archive_class} apart from output {other_index}, "
                    "so the mapping cannot be verified"
                )
        seen[index] = (archive_class, (child, kwargs))
        if archive_class in ("LRCoulomb", "DFTD3"):  # stripped later, so not covered by _check_output_settings
            hidden = _hidden_keys(child, kwargs)
            if archive_class == "DFTD3":
                hidden += [key for key in ("s6", "s8", "a1", "a2") if not hasattr(child, key)]
            unchecked.extend(f"outputs.{name}.{key}" for key in hidden)
        allowed_classes = _RESERVED_OUTPUT_CLASSES.get(name)
        if allowed_classes is not None and archive_class not in allowed_classes:
            problems.append(f"{where}: this name is reserved for {' or '.join(allowed_classes)}, not {archive_class}")
        elif allowed_classes is None:
            names = [n for n, classes in _RESERVED_OUTPUT_CLASSES.items() if archive_class in classes]
            if names:
                problems.append(f"{where}: {archive_class} must be named {' or '.join(names)} in the YAML")
    if problems:
        raise ValueError("The YAML outputs do not match the archive: " + "; ".join(problems) + f". {hint}")
    _warn_unchecked_settings(unchecked)
    return resolved


def _rename_indexed_output_keys(state_dict: Mapping[str, Tensor], names: Mapping[str, str]) -> dict[str, Tensor]:
    """Rename ``outputs.<index>.*`` keys to ``outputs.<name>.*``."""
    renamed = {}
    for key, value in state_dict.items():
        parts = key.split(".", 2)
        if len(parts) == 3 and parts[0] == "outputs" and parts[1] in names:
            key = f"outputs.{names[parts[1]]}.{parts[2]}"
        renamed[key] = value
    return renamed


def _same_setting(value: float | str, expected: float | str) -> bool:
    if isinstance(value, float) and isinstance(expected, (int, float)):
        return math.isclose(value, expected, rel_tol=1e-6)
    return value == expected


def _check_output_settings(model: nn.Module, archive_outputs: Mapping[str, nn.Module]) -> None:
    """Compare the parts of the outputs that a state dict does not carry.

    The converted model takes settings such as ``cutoff_fn``, and modules
    without weights such as the activation of an ``Output``, from the YAML or
    from constructor defaults. A difference from the archive would change its
    results without any mismatched state-dict key, so every submodule is
    compared by name, class and scalar attributes. A submodule that only one
    side has is a mismatch. An attribute that the archive does not expose is
    reported in a ``UserWarning``.
    """
    problems: list[str] = []
    unchecked: list[str] = []
    for name, built_output in model.get_submodule("outputs").named_children():
        if name not in archive_outputs:  # SRCoulomb added by the conversion
            continue
        # MLP() repeats one activation instance, which must not be skipped.
        built_modules = dict(built_output.named_modules(remove_duplicate=False))
        archived_modules = dict(archive_outputs[name].named_modules(remove_duplicate=False))
        for path in dict.fromkeys([*archived_modules, *built_modules]):
            where = f"outputs.{name}.{path}".rstrip(".")
            built, archived = built_modules.get(path), archived_modules.get(path)
            if built is None or archived is None:
                problems.append(f"{where} exists only in the {'archive' if built is None else 'YAML'}")
                continue
            archive_class = _archived_output_class(archived)
            if archive_class != type(built).__name__:
                problems.append(f"{where} is {archive_class} in the archive but {type(built).__name__} in the YAML")
                continue
            for key, value in vars(built).items():
                if key.startswith("_") or key == "training" or not isinstance(value, (bool, int, float, str)):
                    continue
                if not hasattr(archived, key):
                    unchecked.append(f"{where}.{key}")
                    continue
                expected = getattr(archived, key)
                if not _same_setting(value, expected):
                    problems.append(f"{where}.{key} is {expected!r} in the archive but {value!r} in the YAML")
    if problems:
        raise ValueError("The YAML output settings do not match the archive: " + "; ".join(problems) + ".")
    _warn_unchecked_settings(unchecked)


class WeightsMismatchError(RuntimeError):
    """The weights to convert or export do not fit the model built from the YAML config."""


def load_state_dict_strict(
    model: nn.Module,
    state_dict: Mapping[str, Tensor],
    *,
    source: str,
    container: str = "archive",
    removed_outputs: Collection[str],
    filled_later: Collection[str] = (),
) -> None:
    """Load weights for conversion or export, failing if any is left over or left uninitialized.

    Parameters
    ----------
    model : nn.Module
        The model built from the YAML without its long-range modules.
    state_dict : Mapping[str, Tensor]
        The weights to load.
    source : str
        Path of the weights, for the error message.
    container : str
        What the error message calls the source.
    removed_outputs : Collection[str]
        Names of the outputs taken out of the model on purpose. Only their
        weights may be left over.
    filled_later : Collection[str]
        Keys that the caller sets after loading, so they may be missing.

    Raises
    ------
    WeightsMismatchError
        If weights are missing, have no place in the model, or differ in shape.
    """
    mismatch = f"The weights in {source} do not match the model built from the YAML config. "
    advice = f"Check that the YAML describes the architecture of this {container}, including the names of its outputs."
    try:
        load_result = model.load_state_dict(state_dict, strict=False)
    except RuntimeError as exc:  # sizes differ
        raise WeightsMismatchError(f"{mismatch}{exc}\n{advice}") from exc
    missing, unexpected = validate_state_dict_keys(
        load_result.missing_keys, load_result.unexpected_keys, removed_outputs=removed_outputs
    )

    # A dipole or quadrupole head has no weights. Its only state is the table of
    # atomic masses, which the constructor fills, so the YAML may add one.
    outputs = getattr(model, "outputs", None)
    constant_keys = {
        f"outputs.{name}.mass" for name in ("dipole", "quadrupole") if isinstance(getattr(outputs, name, None), Dipole)
    }
    missing = [k for k in missing if k not in constant_keys and k not in filled_later]

    if missing or unexpected:
        raise WeightsMismatchError(
            f"{mismatch}Missing from the {container}: {missing}. Not in the model: {unexpected}. {advice}"
        )


# --- Model loading ---


def load_v1_model(
    jpt_path: str,
    yaml_config_path: str,
    output_path: str | None = None,
    *,
    implemented_species: list[int] | None = None,
    family: str | None = None,
    supports_charged_systems: bool | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, dict]:
    """Load legacy JIT model (v1) and convert to v2 format.

    This is the primary entry point for loading legacy models.

    Parameters
    ----------
    jpt_path : str
        Path to the input JIT-compiled model file (.jpt).
    yaml_config_path : str
        Path to the model YAML configuration file.
    output_path : str, optional
        If provided, save the converted model to this path.
    implemented_species : list[int] | None, optional
        If given, overrides the species list derived from `afv.weight` and ALSO
        NaN-pads `afv.weight` rows for atomic numbers outside this set. Use this
        for models (like aimnet2-rxn) where `afv.weight` is fully populated but
        only a restricted element subset was actually trained. NaN padding makes
        `validate_species=False` at inference time produce immediate
        NaN-propagation rather than plausible-looking nonsense from
        populated-but-untrained rows.
    family : str | None, optional
        Family tag (e.g. `"rxn"`) written into the metadata. Used by the
        calculator to route family-specific safeguards such as the charge
        guard and cross-family energy-scale warning. Omit for legacy families
        that don't declare a family.
    supports_charged_systems : bool | None, optional
        If `False`, the calculator's `validate_species=True` path will raise
        `ValueError` on non-zero charge inputs. Use for families trained only
        on net-neutral systems (zwitterions remain in scope). Omit for
        families with no charge restriction.
    verbose : bool
        Whether to print progress messages.

    Returns
    -------
    model : nn.Module
        The loaded model in v2 format.
    metadata : dict
        Model metadata dictionary with keys:
        - format_version: 2
        - cutoff: float
        - needs_coulomb: bool
        - needs_dispersion: bool
        - coulomb_mode: str
        - coulomb_sr_rc: float | None
        - coulomb_sr_envelope: str | None
        - d3_params: dict | None
        - implemented_species: list[int]
        - family: str | None (only present if `family` kwarg was given)
        - supports_charged_systems: bool | None (only present if kwarg was given)

    Examples
    --------
    Convert a single legacy JIT model to the v2 .pt format:

    >>> from aimnet.models.utils import load_v1_model
    >>> model, metadata = load_v1_model("model.jpt", "config.yaml")

    Convert the four aimnet2-rxn ensemble members with explicit species,
    family, and charge-support declarations (writes AFV-sanitized .pt files
    with rows for elements outside [1, 6, 7, 8] NaN-padded):

    >>> for i in range(4):
    ...     load_v1_model(
    ...         f"_tmp/model_{i+1}.jpt",
    ...         "aimnet/models/aimnet2_rxn.yaml",
    ...         output_path=f"aimnet2_rxn_{i}.pt",
    ...         implemented_species=[1, 6, 7, 8],
    ...         family="rxn",
    ...         supports_charged_systems=False,
    ...     )

    Warnings
    --------
    UserWarning
        If D3 parameter extraction produces zero values.
        If the archive's own species list differs from the one derived from
        `afv.weight` and `implemented_species` is not given.
        If the archive has unnamed outputs and does not expose a setting that
        the YAML gives them.

    Raises
    ------
    ValueError
        If the archive stores its outputs without names (``outputs.0``,
        ``outputs.1``, ...) and they do not match the YAML outputs in number,
        order, class, submodules or settings, or cannot be told apart.
        If the archive has both tabulated (``DFTD3``) and learned (``D3TS``)
        dispersion, or more than one tabulated dispersion output, or if the
        YAML gives an output the other kind of dispersion than the archive.
    TypeError
        If the archive stores its outputs without names and the YAML does not
        name them either.
    KeyError
        If the archive has an LRCoulomb module without an ``rc`` attribute.
    RuntimeError
        If weights are missing from the archive, have no place in the model, or
        differ in shape.

    Notes
    -----
    Unnamed outputs are matched to the YAML outputs by position and take their
    names from the YAML.

    Nothing is written to `output_path` if an error is raised.
    """
    import copy

    import torch
    import yaml

    from aimnet.config import build_module

    # Load YAML config
    with open(yaml_config_path, encoding="utf-8") as f:
        model_config = yaml.safe_load(f)

    # Load JIT model
    if verbose:
        print(f"Loading JIT model from {jpt_path}")
    jit_model = torch.jit.load(jpt_path, map_location="cpu")

    # Extract metadata from JIT
    cutoff = float(jit_model.cutoff)
    _species_kwarg = implemented_species  # rename to avoid shadowing the metadata field below
    if _species_kwarg is not None:
        implemented_species_list = sorted(set(_species_kwarg))
    else:
        implemented_species_list = extract_species(jit_model)

    # Unnamed outputs take their names from the YAML. Everything below works on
    # this one mapping, so LR detection and the weights cannot disagree.
    indexed_outputs = _resolve_indexed_outputs(jit_model, model_config)
    lr_source: nn.Module = jit_model
    if indexed_outputs is not None:
        lr_source = nn.ModuleDict(dict(indexed_outputs.values()))
        if verbose:
            for index, (name, _module) in indexed_outputs.items():
                print(f"  Archive output {index} -> outputs.{name}")

    # Strip LR modules from YAML and add SRCoulomb
    # Note: disp_ptfile is unused here because JIT model already has disp_param0 in its state dict
    split = split_lr_modules(model_config, lr_source)
    core_config, coulomb_mode, needs_dispersion, d3_params, coulomb_sr_rc, coulomb_sr_envelope = split[:6]

    has_embedded_d3ts = has_d3ts_in_config(core_config)

    # Inform user about dispersion handling
    if verbose:
        if needs_dispersion:
            # External dispersion (DFTD3/D3BJ with tabulated params)
            if d3_params is None:
                print("WARNING: Model has DFTD3 module but D3 params extraction failed!")
            elif d3_params.get("s8") == 0.0 and d3_params.get("a1") == 0.0 and d3_params.get("a2") == 0.0:
                print("WARNING: D3 params appear to be all zeros - extraction may have failed!")
                print(f"  Extracted: {d3_params}")
            else:
                print(
                    f"  D3 parameters: s6={d3_params['s6']}, s8={d3_params['s8']}, "
                    f"a1={d3_params['a1']}, a2={d3_params['a2']}"
                )
        else:
            # Check if D3TS is embedded
            if has_embedded_d3ts:
                print("  D3TS dispersion kept embedded (uses NN-predicted C6/alpha)")

    # Embedded LR modules need nbmat_lr: D3TS, or SRCoulomb if the model had LRCoulomb
    has_embedded_lr = has_embedded_d3ts or coulomb_mode == "sr_embedded"

    # Convert config to YAML string
    core_yaml_str = yaml.dump(core_config, default_flow_style=False, sort_keys=False)

    # Build model from modified config
    if verbose:
        print("Building model from YAML config...")
    core_model = build_module(copy.deepcopy(core_config))

    # Cast atomic_shift to float64 BEFORE load_state_dict so the destination
    # buffer can hold full precision when load_state_dict's internal copy_ runs.
    # Order matters: doing this after load_state_dict + a redundant copy_ from
    # the still-float32 source is the bug this fixes.
    if hasattr(core_model, "outputs") and hasattr(core_model.outputs, "atomic_shift"):
        core_model.outputs.atomic_shift.double()
        if verbose:
            print("  Atomic shift cast to float64 before load_state_dict")

    # Load weights from JIT model
    jit_sd = jit_model.state_dict()
    # Species list written by some legacy exports (misspelled there). Species are
    # read from afv.weight, so this one only serves as a cross-check.
    archive_species = jit_sd.pop("impemented_species", None)
    if archive_species is not None and _species_kwarg is None:
        listed_species = sorted(set(archive_species.flatten().tolist()))
        if listed_species != implemented_species_list:
            warnings.warn(
                f"The archive lists the species {listed_species}, but its afv.weight has parameters for "
                f"{implemented_species_list}. The converted model declares the latter; pass `implemented_species` "
                "to load_v1_model to restrict it.",
                UserWarning,
                stacklevel=2,
            )
    if indexed_outputs is not None:
        # The YAML chose the names here, so the shift may not be `atomic_shift`.
        convert_atomic_shifts_to_float64(core_model)
        _check_output_settings(core_model, dict(indexed_outputs.values()))
        jit_sd = _rename_indexed_output_keys(jit_sd, {i: name for i, (name, _module) in indexed_outputs.items()})
    load_state_dict_strict(core_model, jit_sd, source=jpt_path, removed_outputs=split.removed_outputs)
    if verbose:
        print("Loaded weights successfully")

    core_model.eval()

    # Create metadata
    needs_coulomb = coulomb_mode == "sr_embedded"
    metadata = {
        "format_version": 2,
        "model_yaml": core_yaml_str,
        "cutoff": cutoff,
        "needs_coulomb": needs_coulomb,
        "needs_dispersion": needs_dispersion,
        "coulomb_mode": coulomb_mode,
        "coulomb_sr_rc": coulomb_sr_rc if needs_coulomb else None,
        "coulomb_sr_envelope": coulomb_sr_envelope if needs_coulomb else None,
        "d3_params": d3_params if needs_dispersion else None,
        "has_embedded_lr": has_embedded_lr,
        "has_embedded_d3ts": has_embedded_d3ts,
        "implemented_species": implemented_species_list,
    }
    if family is not None:
        metadata["family"] = family
    if supports_charged_systems is not None:
        metadata["supports_charged_systems"] = bool(supports_charged_systems)

    # AFV row sanitization: when the caller declares the supported species
    # explicitly, NaN-pad rows for elements outside that set so
    # validate_species=False at inference time produces NaN-propagation
    # instead of plausible-looking garbage from populated-but-untrained rows.
    if _species_kwarg is not None:
        afv = core_model.afv.weight.data
        # Build a row-mask: True for rows to NaN (everything except row 0 placeholder
        # and the supported species rows).
        mask = torch.ones(afv.shape[0], dtype=torch.bool, device=afv.device)
        mask[0] = False
        for z in implemented_species_list:
            if 0 <= z < afv.shape[0]:
                mask[z] = False
        afv[mask] = float("nan")

    # Save if output path provided
    if output_path is not None:
        save_data = {**metadata, "state_dict": core_model.state_dict()}
        torch.save(save_data, output_path)
        if verbose:
            print(f"\nSaved model to {output_path}")
            print(f"  cutoff: {cutoff:.3f}")
            print(f"  needs_coulomb: {needs_coulomb}")
            print(f"  needs_dispersion: {needs_dispersion}")
            print(f"  has_embedded_lr: {has_embedded_lr}")

    return core_model, metadata

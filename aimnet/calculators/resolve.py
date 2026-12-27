"""Model-source resolution for :class:`~aimnet.calculators.AIMNet2Calculator`.

Owns the dispatch between registry names/aliases, Hugging Face repo ids,
local HF-style directories, plain file paths, and raw ``nn.Module`` objects,
plus the family-policy reconciliation applied to the resolved metadata.
"""

import os
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from torch import nn

from aimnet.models.artifact_validation import (
    is_explicit_local_path,
    is_legacy_jit_path,
    resolve_model_import_policy,
    uses_default_model_import_settings,
)
from aimnet.models.base import load_model, load_registry_model

from .model_registry import (
    get_family_policy,
    get_model_path,
    get_registry_model_family,
    try_resolve_registry_model_name,
)

# Inline org/name pattern — exactly one slash, both segments alphanumeric+._-
# This avoids importing optional HF deps for ordinary file paths containing slashes.
_HF_ID_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
_load_registry_model = load_registry_model


@dataclass(frozen=True)
class ModelSource:
    """What a model string refers to; see :func:`classify_model_source`.

    Attributes
    ----------
    name : str
        The string as given.
    kind : str
        One of the kinds listed in :func:`classify_model_source`.
    registry_name : str | None
        The key under ``models:`` that a single calculator loads for ``name``,
        or None when ``name`` is not a registry name or alias.
    family : str | None
        The registry family tag, for registry sources only.
    """

    name: str
    kind: Literal["registry_family", "registry_member", "local_directory", "local_file", "hf_repo", "unknown"]
    registry_name: str | None = None
    family: str | None = None


def _names_one_member(name: str, registry_name: str) -> bool:
    """Whether a registry name or alias carries the member index of the entry it resolves to."""
    index = re.search(r"_\d+$", registry_name)
    return name == registry_name or (index is not None and name.endswith(index.group()))


def classify_model_source(name: str) -> ModelSource:
    """Decide what a model string refers to, without loading or downloading anything.

    The kinds, in order of precedence:

    1. An explicit path (absolute, or starting with ``./`` or ``../``) is a
       ``local_directory`` if it is a directory and a ``local_file`` otherwise,
       whether or not it exists.
    2. A key under ``models:`` in the registry, or an alias ending in the same
       ``_<index>`` as the key it points to (``aimnet2_wb97m_d3_2``), is a
       ``registry_member``. Any other alias (``aimnet2``, ``aimnet2_2025``) is
       a ``registry_family``; a single calculator loads the member named by
       ``registry_name`` for it. Registry names win over local files and
       directories of the same name.
    3. An existing directory is a ``local_directory`` and an existing file a
       ``local_file``.
    4. A bare family tag under ``families:`` (``wb97m-d3``) is a
       ``registry_family`` with ``registry_name=None``: it names no single
       model, so a single calculator does not accept it.
    5. A string of the form ``org/name`` is an ``hf_repo``.
    6. Anything else is ``unknown``.
    """
    if is_explicit_local_path(name):
        return ModelSource(name, "local_directory" if os.path.isdir(name) else "local_file")
    registry_name = try_resolve_registry_model_name(name)
    if registry_name is not None:
        kind: Literal["registry_member", "registry_family"] = (
            "registry_member" if _names_one_member(name, registry_name) else "registry_family"
        )
        return ModelSource(name, kind, registry_name, get_registry_model_family(registry_name))
    if os.path.isdir(name):
        return ModelSource(name, "local_directory")
    if os.path.isfile(name):
        return ModelSource(name, "local_file")
    if get_family_policy(name).members:
        return ModelSource(name, "registry_family", family=name)
    if _HF_ID_RE.match(name):
        return ModelSource(name, "hf_repo")
    return ModelSource(name, "unknown")


def _apply_family_defaults(metadata: Mapping[str, Any], registry_family: str | None) -> dict[str, Any]:
    """Apply calculator-side compatibility defaults for released model families."""
    metadata = dict(metadata)
    if registry_family is not None:
        metadata_family = metadata.get("family")
        if metadata_family is None:
            metadata["family"] = registry_family
        elif metadata_family != registry_family:
            raise ValueError(
                f"Registry family '{registry_family}' does not match model metadata family "
                f"'{metadata_family}'. Refusing to load ambiguous energy scale."
            )

    policy = get_family_policy(metadata.get("family"))

    if policy.supports_charged_systems is not None:
        supports_charged = metadata.get("supports_charged_systems")
        if supports_charged is None:
            metadata["supports_charged_systems"] = policy.supports_charged_systems
        elif supports_charged is not policy.supports_charged_systems:
            raise ValueError(
                f"aimnet2-{policy.family} models must declare "
                f"supports_charged_systems={policy.supports_charged_systems}."
            )

    if policy.posthoc_d3_params is not None and not metadata.get("has_embedded_d3ts", False):
        metadata["needs_dispersion"] = True
        if metadata.get("d3_params") is None:
            metadata["d3_params"] = dict(policy.posthoc_d3_params)

    return metadata


def resolve_model(
    model: str | nn.Module,
    *,
    device: str,
    ensemble_member: int = 0,
    revision: str | None = None,
    token: str | None = None,
    model_import_paths: Collection[str] | None = None,
    model_import_mode: Literal["extend", "replace", "unsafe"] = "extend",
) -> tuple[nn.Module, Mapping[str, Any] | None, float]:
    """Resolve a model source and move the resulting module to ``device``.

    Parameters
    ----------
    model
        Registry name or alias, local model path, Hugging Face repository or
        local HF-format directory, or an existing module.
    device
        Device on which to place the model.
    ensemble_member
        Zero-based member selected from a Hugging Face ensemble.
    revision
        Hugging Face repository revision, branch, or tag.
    token
        Hugging Face access token for private repositories.
    model_import_paths, model_import_mode
        Import settings for a direct local v2 artifact or a complete Hugging
        Face repository. Path syntax and modes match
        :func:`aimnet.models.base.load_model`.

    Returns
    -------
    tuple
        ``(module, metadata, cutoff)`` with family defaults applied. Registry
        names and aliases, registry HF fallback, raw modules, and ``.jpt``
        files accept only ``model_import_paths=None`` and
        ``model_import_mode="extend"``.
    """
    resolve_model_import_policy(model_import_paths, model_import_mode)
    customized = not uses_default_model_import_settings(model_import_paths, model_import_mode)
    metadata: Mapping[str, Any] | None = None
    registry_family: str | None = None
    if isinstance(model, str):
        if is_legacy_jit_path(model) and customized:
            raise ValueError("Import settings are not supported for .jpt sources.")
        source = classify_model_source(model)
        if source.registry_name is not None:
            if customized:
                raise ValueError("Custom import settings are forbidden for registry models.")
            registry_family = source.family
            p = get_model_path(source.registry_name)
            module, metadata = _load_registry_model(p, device=device)
        elif source.kind in ("hf_repo", "local_directory"):
            # Lazy import keeps the Hugging Face dependencies optional.
            try:
                from aimnet.calculators.hf_hub import load_from_hf_repo
            except ImportError:
                raise ImportError(
                    f"Loading from HF repo '{model}' requires huggingface_hub and safetensors. "
                    "Install with: pip install 'aimnet[hf]' — or on conda: conda install -c conda-forge huggingface_hub safetensors"
                ) from None
            module, metadata = load_from_hf_repo(
                model,
                ensemble_member=ensemble_member,
                device=device,
                revision=revision,
                token=token,
                model_import_paths=model_import_paths,
                model_import_mode=model_import_mode,
            )
        else:
            # get_model_path raises for a string that is neither a registry name nor a file.
            p = model if is_explicit_local_path(model) else get_model_path(model)
            module, metadata = load_model(
                p,
                device=device,
                model_import_paths=model_import_paths,
                model_import_mode=model_import_mode,
            )
        cutoff = metadata["cutoff"]
    elif isinstance(model, nn.Module):
        if customized:
            raise ValueError("Import settings are not supported for raw nn.Module sources.")
        module = model.to(device)
        cutoff = getattr(module, "cutoff", 5.0)
        metadata = cast(Mapping[str, Any] | None, getattr(module, "metadata", None))
        if metadata is None:
            metadata = cast(Mapping[str, Any] | None, getattr(module, "_metadata", None))
    else:
        raise TypeError("Invalid model type/name.")

    if metadata is not None:
        metadata = _apply_family_defaults(metadata, registry_family)
        module._metadata = metadata  # type: ignore[assignment]

    return module, metadata, cutoff

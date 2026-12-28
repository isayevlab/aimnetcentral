"""Hugging Face Hub integration for AIMNet2 models.

Enables loading models from HF repos containing safetensors weights + config.json.
Supports both local directories and HF repo IDs (e.g. "isayevlab/aimnet2-wb97m-d3").

Security: model_yaml in config.json is validated before construction. Direct
repositories may customize the import set; registry fallback always uses the
shared immutable set.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

try:
    from huggingface_hub import snapshot_download as _snapshot_download
except ImportError:  # pragma: no cover - exercised through optional-dependency tests
    _snapshot_download = None

try:
    from safetensors.torch import load_file as _load_safetensors_file
except ImportError:  # pragma: no cover - exercised through optional-dependency tests
    _load_safetensors_file = None

from aimnet.calculators._graph_options import external_stacklevel
from aimnet.calculators.model_registry import (
    get_family_policy,
    get_registry_model_family,
    get_registry_model_path,
    try_resolve_registry_model_name,
)
from aimnet.models.artifact_validation import (
    REGISTRY_IMPORT_POLICY,
    resolve_model_import_policy,
    uses_default_model_import_settings,
    validate_model_metadata,
    validate_model_yaml,
    validate_registry_v2_artifact,
)
from aimnet.models.base import ModelMetadata, assemble_v2_model

# Organization of the released models; only its repositories get a family from their names. The Hub ignores case.
OFFICIAL_HF_ORG = "isayevlab"

_HF_ROUTING_CONFIG_KEYS = frozenset({
    "config_schema_version",
    "family_name",
    "member_names",
    "ensemble_size",
})
_ARTIFACT_METADATA_KEYS = frozenset({
    "format_version",
    "model_yaml",
    "cutoff",
    "needs_coulomb",
    "needs_dispersion",
    "coulomb_mode",
    "coulomb_sr_rc",
    "coulomb_sr_envelope",
    "d3_params",
    "has_embedded_lr",
    "has_embedded_d3ts",
    "implemented_species",
    "family",
    "supports_charged_systems",
})


def is_hf_repo_id(model: str) -> bool:
    """Check if a string looks like a HF repo ID (org/name format).

    Uses strict pattern: exactly one slash, alphanumeric+hyphen segments.
    """
    parts = model.split("/")
    if len(parts) != 2:
        return False
    org, name = parts
    pattern = re.compile(r"^[a-zA-Z0-9._-]+$")
    if not (pattern.match(org) and pattern.match(name)):
        return False
    return not Path(model).exists()


def _extract_sr_coulomb_from_config(config: Mapping[str, object]) -> tuple[float | None, str | None]:
    """Extract an unambiguous SRCoulomb pair from parsed model config.

    Duplicate identical definitions are treated as one pair. Distinct pairs
    are rejected because no single metadata value can describe the model.
    """
    pairs = _find_srcoulomb_params(config)
    if len(pairs) > 1:
        raise ValueError(f"ambiguous SRCoulomb definitions contain distinct parameter pairs: {sorted(pairs)!r}.")
    return next(iter(pairs), (None, None))


def _find_srcoulomb_params(obj: object) -> set[tuple[float, str]]:
    """Recursively collect complete SRCoulomb ``(rc, envelope)`` pairs."""
    pairs: set[tuple[float, str]] = set()
    if isinstance(obj, dict):
        class_name = obj.get("class")
        if isinstance(class_name, str) and class_name.endswith("SRCoulomb"):
            kwargs = obj.get("kwargs", {})
            if isinstance(kwargs, Mapping):
                rc = kwargs.get("rc")
                envelope = kwargs.get("envelope")
                if rc is not None and envelope is not None:
                    if not isinstance(envelope, str):
                        raise ValueError("SRCoulomb model_yaml field 'coulomb_sr_envelope' must be a supported string.")
                    validate_model_metadata({
                        "coulomb_sr_rc": rc,
                        "coulomb_sr_envelope": envelope,
                    })
                    pairs.add((float(rc), envelope))
        for value in obj.values():
            pairs.update(_find_srcoulomb_params(value))
    elif isinstance(obj, list):
        for item in obj:
            pairs.update(_find_srcoulomb_params(item))
    return pairs


def _derive_sr_coulomb_metadata(config: dict, model_config: Mapping[str, object]) -> None:
    """Validate and fill short-range Coulomb metadata from complete model YAML."""
    coulomb_sr_rc, coulomb_sr_envelope = _extract_sr_coulomb_from_config(model_config)
    explicit_rc = config.get("coulomb_sr_rc")
    explicit_envelope = config.get("coulomb_sr_envelope")
    discovered = coulomb_sr_rc is not None and coulomb_sr_envelope is not None

    if discovered and explicit_rc is not None and float(explicit_rc) != coulomb_sr_rc:
        raise ValueError(
            "config.json field 'coulomb_sr_rc' conflicts with the SRCoulomb value discovered in model_yaml."
        )
    if discovered and explicit_envelope is not None and explicit_envelope != coulomb_sr_envelope:
        raise ValueError(
            "config.json field 'coulomb_sr_envelope' conflicts with the SRCoulomb value discovered in model_yaml."
        )

    needs_sr_pair = config.get("coulomb_mode", "none") == "sr_embedded"
    if needs_sr_pair and (explicit_rc is None or explicit_envelope is None) and not discovered:
        raise ValueError(
            "sr_embedded metadata with an omitted Coulomb field requires exactly one distinct complete "
            "SRCoulomb parameter pair in model_yaml."
        )

    if explicit_rc is None and discovered:
        config["coulomb_sr_rc"] = coulomb_sr_rc
    if explicit_envelope is None and discovered:
        config["coulomb_sr_envelope"] = coulomb_sr_envelope


def _validate_ensemble_member(ensemble_member: object) -> int:
    if type(ensemble_member) is not int or ensemble_member < 0:
        raise ValueError("ensemble_member must be a non-boolean integer greater than or equal to zero.")
    return ensemble_member


def _validated_member_names(config: Mapping[str, Any], ensemble_member: int) -> list[str] | None:
    if "member_names" not in config:
        return None
    member_names = config["member_names"]
    if (
        not isinstance(member_names, list)
        or not member_names
        or any(not isinstance(name, str) for name in member_names)
    ):
        raise ValueError("config.json field 'member_names' must be a nonempty list of strings.")
    if ensemble_member >= len(member_names):
        raise ValueError(
            f"ensemble_member {ensemble_member} is out of range for config.json 'member_names' "
            f"with {len(member_names)} entries."
        )
    return member_names


def _complete_model_metadata(config: Mapping[str, Any]) -> ModelMetadata:
    format_version = config.get("format_version", 2)
    if type(format_version) is not int or format_version != 2:
        raise ValueError("HF model metadata field 'format_version' must be integer 2.")
    return {
        "format_version": format_version,
        "cutoff": config["cutoff"],
        "needs_coulomb": config.get("needs_coulomb", False),
        "needs_dispersion": config.get("needs_dispersion", False),
        "coulomb_mode": config.get("coulomb_mode", "none"),
        "coulomb_sr_rc": config.get("coulomb_sr_rc"),
        "coulomb_sr_envelope": config.get("coulomb_sr_envelope"),
        "d3_params": config.get("d3_params"),
        "has_embedded_lr": config.get("has_embedded_lr", False),
        "implemented_species": config.get("implemented_species", []),
        "family": config.get("family"),
        "supports_charged_systems": config.get("supports_charged_systems"),
        "has_embedded_d3ts": config.get("has_embedded_d3ts", False),
    }


def _validate_registry_fallback_config(
    family_config: Mapping[str, Any],
    registry_metadata: Mapping[str, Any],
) -> ModelMetadata:
    unsupported = set(family_config) - _HF_ROUTING_CONFIG_KEYS - _ARTIFACT_METADATA_KEYS
    if unsupported:
        fields = ", ".join(repr(field) for field in sorted(unsupported))
        raise ValueError(
            f"Registry HF fallback config fields {fields} are not permitted; "
            "family config may contain only routing fields and matching artifact metadata."
        )

    metadata = _complete_model_metadata(registry_metadata)
    authoritative: dict[str, Any] = {"model_yaml": registry_metadata["model_yaml"], **metadata}
    for key in _ARTIFACT_METADATA_KEYS & family_config.keys():
        if family_config[key] != authoritative[key]:
            raise ValueError(
                f"Registry HF fallback config field {key!r} conflicts with authoritative registry metadata."
            )
    return metadata


def _fetch_pt_metadata_from_registry(
    config: dict,
    repo_id_or_path: str,
    ensemble_member: int,
) -> tuple[dict, dict[str, object]]:
    """Fetch full ``.pt`` metadata from the model registry as a fallback.

    Used when the HF repo's config.json (family-level schema v1) was uploaded
    without fields like model_yaml, d3_params, coulomb_sr_rc, etc. The member
    name is looked up from the config's member_names list, then the registry
    artifact is loaded to extract all metadata.

    Returns the full .pt metadata dict (everything except state_dict) and the
    already validated parsed model configuration.
    """
    ensemble_member = _validate_ensemble_member(ensemble_member)
    member_names = _validated_member_names(config, ensemble_member)
    if member_names is not None:
        member_name = member_names[ensemble_member]
    else:
        # Derive from family_name or repo slug via the registry's family policy
        # (repo slugs carry the "aimnet2-" prefix, family tags don't).
        family_name = config.get("family_name") or Path(repo_id_or_path).name
        policy = get_family_policy(family_name)
        if not policy.members:
            policy = get_family_policy(family_name.removeprefix("aimnet2-"))
        candidates = policy.members
        if not candidates:
            raise ValueError(
                f"config.json in '{repo_id_or_path}' has no 'model_yaml' field and "
                "no 'member_names' list to look up a fallback. "
                "Please re-upload the repo with a config.json that includes 'model_yaml'."
            )
        if ensemble_member >= len(candidates):
            raise ValueError(
                f"ensemble_member {ensemble_member} is out of range for family {family_name!r} "
                f"with {len(candidates)} registry members."
            )
        member_name = candidates[ensemble_member]

    warnings.warn(
        f"config.json in '{repo_id_or_path}' is missing fields (model_yaml, d3_params, etc.). "
        f"Falling back to the model registry for member '{member_name}'. "
        "Re-upload the HF repo with a complete config.json to avoid this.",
        UserWarning,
        stacklevel=5,
    )

    pt_path = get_registry_model_path(member_name)
    data = torch.load(pt_path, map_location="cpu", weights_only=True)
    try:
        model_config, _ = validate_registry_v2_artifact(data)
    except ValueError as exc:
        raise ValueError(f"Invalid registry .pt file for '{member_name}': {exc}") from exc
    # Return everything except state_dict
    return ({k: v for k, v in data.items() if k != "state_dict"}, model_config)


def load_from_hf_repo(
    repo_id_or_path: str,
    ensemble_member: int = 0,
    device: str = "cpu",
    revision: str | None = None,
    token: str | None = None,
    *,
    model_import_paths: Collection[str] | None = None,
    model_import_mode: Literal["extend", "replace", "unsafe"] = "extend",
) -> tuple[nn.Module, ModelMetadata]:
    """Load an AIMNet2 model from a Hugging Face repo or HF-format directory.

    Parameters
    ----------
    repo_id_or_path : str
        Repository ID, such as ``"isayevlab/aimnet2-wb97m-d3"``, or a local
        directory containing ``config.json`` and safetensors weights.
    ensemble_member : int
        Zero-based ensemble member to load.
    device : str
        Device on which to load the model.
    revision : str, optional
        Repository revision, branch, or tag.
    token : str, optional
        Hugging Face access token for private repositories.
    model_import_paths : Collection[str] | None, optional
        Trusted imports for a complete repository containing ``model_yaml``.
    model_import_mode : {"extend", "replace", "unsafe"}, optional
        How to combine trusted imports; see
        :func:`aimnet.models.base.load_model`. Registry fallback accepts only
        ``model_import_paths=None`` and ``model_import_mode="extend"``.

    Returns
    -------
    model : nn.Module
        The loaded model with weights.
    metadata : ModelMetadata
        Model metadata dictionary.

    Notes
    -----
    If the config of an ``isayevlab`` repository records no ``family``, the
    metadata get the registry family that ``member_names``, ``family_name``,
    or the repository name stands for; contradictory names raise
    ``ValueError``. For any other repository, and for every local directory,
    such names only give a warning. ``AIMNet2Calculator`` applies the defaults
    of the family that the metadata name.
    """
    ensemble_member = _validate_ensemble_member(ensemble_member)
    policy = resolve_model_import_policy(model_import_paths, model_import_mode)
    customized = not uses_default_model_import_settings(model_import_paths, model_import_mode)
    local_dir = _resolve_repo(repo_id_or_path, ensemble_member, revision, token, include_weights=False)

    config = _read_config(local_dir)
    validate_model_metadata(config)
    member_names = _validated_member_names(config, ensemble_member)

    # Validate model_yaml imports before build_module().
    # Family-level configs (config_schema_version=1 uploaded to HF) may not
    # include model_yaml or other per-member fields. Fall back to loading them
    # from the registry artifact.
    _pt_meta: Mapping[str, Any] | None = None
    model_config: dict[str, object]
    model_yaml = config.get("model_yaml")
    if model_yaml is None:
        if customized:
            raise ValueError("Custom import settings are forbidden for registry HF fallback.")
        _pt_meta, model_config = _fetch_pt_metadata_from_registry(config, repo_id_or_path, ensemble_member)
        metadata = _validate_registry_fallback_config(config, _pt_meta)
        validate_model_metadata(
            metadata,
            require_cutoff=True,
            require_structural_consistency=True,
            require_cross_field_consistency=True,
        )
        construction_policy = REGISTRY_IMPORT_POLICY
        unexpected: Literal["warn", "error"] = "error"
    else:
        model_config = validate_model_yaml(
            model_yaml,
            model_import_paths=model_import_paths,
            model_import_mode=model_import_mode,
        )
        _derive_sr_coulomb_metadata(config, model_config)
        validate_model_metadata(config, require_cutoff=True)
        metadata = _complete_model_metadata(config)
        validate_model_metadata(
            metadata,
            require_cutoff=True,
            require_structural_consistency=True,
        )
        construction_policy = policy
        unexpected = "warn"
    metadata["family"], unrecorded = _resolve_family(config, member_names, metadata["family"], repo_id_or_path)
    if unrecorded:
        _warn_family_not_recorded(unrecorded, metadata, repo_id_or_path)

    # Resolve and read weights only after final metadata passes source-specific
    # structural or canonical validation.
    snapshot_revision = _snapshot_revision(local_dir, revision)
    local_dir = _resolve_repo(
        repo_id_or_path,
        ensemble_member,
        snapshot_revision,
        token,
        include_weights=True,
    )

    st_name = f"ensemble_{ensemble_member}.safetensors"
    st_path = local_dir / st_name
    if not st_path.exists():
        raise FileNotFoundError(f"{st_name} not found in {local_dir}")
    if _load_safetensors_file is None:
        raise ImportError(
            'Hugging Face support requires huggingface_hub and safetensors. Install with `pip install "aimnet[hf]"` — or on conda: conda install -c conda-forge huggingface_hub safetensors'
        )
    state_dict = _load_safetensors_file(str(st_path), device="cpu")

    model = assemble_v2_model(
        model_config,
        state_dict,
        metadata,
        policy=construction_policy,
        device=device,
        source=str(st_path),
        unexpected=unexpected,
    )
    attached_metadata: ModelMetadata = model.__dict__["_metadata"]
    return model, attached_metadata


def _read_config(local_dir: Path) -> dict[str, Any]:
    config_path = local_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {local_dir}")
    config = json.loads(config_path.read_text())
    if not isinstance(config, Mapping):
        raise TypeError("config.json root must be a mapping.")
    return dict(config)


@dataclass(frozen=True)
class HFEnsembleInfo:
    """What the ``config.json`` and the name of a repository or directory say about its ensemble.

    Attributes
    ----------
    revision : str | None
        Commit hash that ``config.json`` was read from. Passing it as
        ``revision`` for every member keeps them on one revision. For a local
        directory this is the caller's ``revision``, which is not used there.
    n_members : int | None
        Declared number of members, or None if the config does not say.
    family : str | None
        Registry family shared by all members: the ``family`` field, else the
        family of the ``member_names``, else ``family_name``, else, only for
        an ``isayevlab`` repository, the repository name. Tags and aliases
        count in any case, also with an ``aimnet2-`` prefix. None when nothing
        is declared, when the declared family is not in the registry, or when
        only some of the ``member_names`` are in the registry and the name of
        an ``isayevlab`` repository does not settle it.
    mentioned_families : tuple[str, ...]
        Every registry family that one of these fields names, also when
        ``family`` is None or differs. If no ``family`` is recorded, the name
        of the repository or directory counts too.
    """

    revision: str | None
    n_members: int | None
    family: str | None
    mentioned_families: tuple[str, ...] = ()


def read_hf_ensemble_info(
    repo_id_or_path: str, *, revision: str | None = None, token: str | None = None
) -> HFEnsembleInfo:
    """Read the ensemble declared by a Hugging Face repo or HF-format directory, without its weights.

    The repository is resolved once. Raises ``ValueError`` when the config
    contradicts itself, or when the commit of a remote repository cannot be
    determined, because separately resolved members could then come from
    different revisions. The names in an ``isayevlab`` repository must agree,
    as they must for loading one of its models.
    """
    local_dir = _resolve_repo(repo_id_or_path, 0, revision, token, include_weights=False)
    commit = _snapshot_revision(local_dir, None)
    if commit is None and not Path(repo_id_or_path).is_dir():
        raise ValueError(
            f"Could not determine the commit of Hugging Face repo '{repo_id_or_path}', so its members might come "
            "from different revisions. Download the repo and pass the local directory instead."
        )
    config = _read_config(local_dir)
    names = _validated_member_names(config, 0)
    size = config.get("ensemble_size")
    if size is not None and (type(size) is not int or size < 1):
        raise ValueError("config.json field 'ensemble_size' must be a positive integer.")
    if names is not None and size is not None and len(names) != size:
        raise ValueError(
            f"config.json in '{repo_id_or_path}' declares ensemble_size {size} but lists {len(names)} member_names."
        )
    by_config, mentioned = _declared_families(config, names, repo_id_or_path)
    family, unrecorded = _resolve_family(config, names, config.get("family"), repo_id_or_path)
    return HFEnsembleInfo(
        revision=commit or revision,
        n_members=len(names) if names is not None else size,
        family=by_config or _named_family(family or ""),  # a recorded tag may be outside the registry
        mentioned_families=tuple(dict.fromkeys((*mentioned, *unrecorded))),
    )


def _string_field(config: Mapping[str, Any], field: str) -> str | None:
    value = config.get(field)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"config.json field '{field}' must be a string or null.")
    return value


def _named_family(name: str) -> str | None:
    """Registry family that ``name`` stands for in any case: a tag, a name, an alias, or ``aimnet2-<tag>``."""
    name = name.lower()
    if try_resolve_registry_model_name(name) is not None:
        return get_registry_model_family(name)
    return get_family_policy(re.sub(r"^aimnet2[-_]", "", name)).family


def _declared_families(
    config: Mapping[str, Any], member_names: list[str] | None, source: str
) -> tuple[str | None, tuple[str, ...]]:
    """Return ``family`` and ``mentioned_families`` of :class:`HFEnsembleInfo`."""
    explicit, family_name = _string_field(config, "family"), _string_field(config, "family_name")
    by_tag = _named_family(explicit) if explicit is not None else None
    by_name = _named_family(family_name) if family_name is not None else None
    by_member = [_named_family(name) for name in member_names or ()]
    found = {family for family in by_member if family is not None}
    if explicit is not None:
        found.add(by_tag or explicit)
    if len(found) > 1:
        raise ValueError(
            f"config.json in '{source}' mixes model families {sorted(found)}; their energy scales are not comparable."
        )
    mentioned = tuple(dict.fromkeys(family for family in (by_tag, *by_member, by_name) if family is not None))
    if explicit is not None:
        return by_tag, mentioned  # None for a tag that is not in the registry
    if found:
        # Registry members listed next to unknown ones say nothing about the latter.
        return (found.pop() if None not in by_member else None), mentioned
    return by_name, mentioned


def _resolve_family(
    config: Mapping[str, Any], member_names: list[str] | None, recorded: str | None, source: str
) -> tuple[str | None, tuple[str, ...]]:
    """Decide the family of a repository or directory whose model artifact records ``recorded``.

    Returns the family for the metadata of its models, and the registry
    families that its names stand for if that family is left unknown. Only the
    names in an official repository are trusted to tell the family. Elsewhere
    the model may have been retrained, and then the defaults of the family
    could be wrong.
    """
    is_local = Path(source).is_dir()  # also for a relative path like "isayevlab/aimnet2-pd"; see _resolve_repo
    by_repo = _named_family(Path(source).absolute().name if is_local else source.rpartition("/")[2])
    if not is_local and source.partition("/")[0].casefold() == OFFICIAL_HF_ORG:
        by_config, mentioned = _declared_families(config, member_names, source)
        family = by_config or by_repo
        if family is not None:
            # A recorded family decides over family_name, but it must agree with the repository name.
            named = {family, *(mentioned if recorded is None else (recorded,)), *((by_repo,) if by_repo else ())}
            if len(named) > 1:
                raise ValueError(
                    f"The name and the config.json of '{source}' stand for different model families {sorted(named)}. "
                    "Refusing to load ambiguous energy scale."
                )
            return family, ()
    if recorded:
        return recorded, ()
    names = [name for name in (*(member_names or ()), config.get("family_name")) if isinstance(name, str)]
    found = (family for family in (*map(_named_family, names), by_repo) if family is not None)
    return recorded, tuple(dict.fromkeys(found))


def _missing_family_defaults(family: str, metadata: Mapping[str, Any]) -> list[str]:
    """Defaults that ``resolve._apply_family_defaults`` would add to ``metadata`` that recorded ``family``."""
    policy = get_family_policy(family)
    missing = []
    has_dispersion = metadata.get("needs_dispersion") and metadata.get("d3_params") is not None
    if policy.posthoc_d3_params is not None and not metadata.get("has_embedded_d3ts") and not has_dispersion:
        missing.append(f"DFT-D3 dispersion correction of '{family}'")
    if policy.supports_charged_systems not in (None, metadata.get("supports_charged_systems")):
        missing.append(f"supports_charged_systems={policy.supports_charged_systems} of '{family}'")
    return missing


def _warn_family_not_recorded(families: tuple[str, ...], metadata: Mapping[str, Any], source: str) -> None:
    missing = [default for family in families for default in _missing_family_defaults(family, metadata)]
    # Without missing defaults the results do not change, but checks that compare families cannot see this model.
    effect = "calc.metadata['family'] is not set" + (
        f" and these family defaults are not applied: {', '.join(missing)}" if missing else ""
    )
    warnings.warn(
        f"The name or the config.json of '{source}' suggests the model family {' or '.join(map(repr, families))}, "
        f"but config.json does not record a family, so {effect}. If the model belongs to that family, add "
        f'"family": "{families[0] if len(families) == 1 else "<family>"}" to config.json.',
        UserWarning,
        stacklevel=external_stacklevel(),
    )


def _snapshot_revision(local_dir: Path, requested_revision: str | None) -> str | None:
    """Return the immutable commit encoded by a standard HF snapshot path.

    Local directories and test doubles that do not use the Hub cache layout
    retain the caller's requested revision.
    """
    commit = local_dir.name
    if local_dir.parent.name == "snapshots" and re.fullmatch(r"[0-9a-fA-F]{40,64}", commit):
        return commit
    return requested_revision


def _resolve_repo(
    repo_id_or_path: str,
    ensemble_member: int,
    revision: str | None,
    token: str | None,
    *,
    include_weights: bool = True,
) -> Path:
    """Resolve a HF repo ID to a local directory (downloading if needed).

    Uses snapshot_download (documented API) instead of hf_hub_download.
    """
    local = Path(repo_id_or_path)
    if local.is_dir():
        return local

    allow_patterns = ["config.json"]
    if include_weights:
        allow_patterns.append(f"ensemble_{ensemble_member}.safetensors")
    if _snapshot_download is None:
        raise ImportError(
            'Hugging Face support requires huggingface_hub and safetensors. Install with `pip install "aimnet[hf]"` — or on conda: conda install -c conda-forge huggingface_hub safetensors'
        )
    local_dir = _snapshot_download(
        repo_id=repo_id_or_path,
        allow_patterns=allow_patterns,
        revision=revision,
        token=token,
    )

    return Path(local_dir)

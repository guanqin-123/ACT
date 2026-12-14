"""Generate the shared backend and pipeline flags and resolve their precedence.

Keep parsing independent of model loading, torch and the verification cascade.
The backend registry owns subsection types and override prefixes. CLI-only aliases
such as --hz-* and --bab are handled here.
"""

import argparse
from dataclasses import fields, replace
import json
import os
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from act.config.bab_options import FRONTIER_MEM_HELP
from act.config.config import (
    BaBConfig, BackendConfig, _BACKEND_SUBCONFIGS, _BACKEND_SUBCONFIG_PREFIX,
)


# Nested architecture data is passed through the generation YAML file.
_FILE_ONLY_OVERRIDES = frozenset({"gen_net_factory"})


def _strip_optional(tp: Any) -> Any:
    origin = get_origin(tp)
    if origin in (Union, UnionType):
        args = [arg for arg in get_args(tp) if arg is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _parse_config_value(tp: Any):
    base = _strip_optional(tp)
    origin = get_origin(base)
    if base in (int, float, str):
        return base
    if origin in (Union, UnionType) and get_args(base) == (int, str):
        def _parse_batch_size(raw: str) -> int | str:
            return "auto" if raw == "auto" else int(raw)
        return _parse_batch_size
    if origin is list:
        def _parse_list(raw: str) -> list[Any]:
            if raw.strip().startswith("["):
                value = json.loads(raw)
                if not isinstance(value, list):
                    raise argparse.ArgumentTypeError("expected a JSON list")
                return value
            return [item for item in raw.split(",") if item]
        return _parse_list
    return str


def _add_dataclass_config_args(
    parser: argparse.ArgumentParser,
    bab_group: argparse._ArgumentGroup | None = None,
    bab_helps: dict[str, str] | None = None,
) -> None:
    """Expose all BackendConfig dataclass fields without hand-maintained drift.

    With ``bab_helps`` (BaBConfig field -> help text, in flag order) only those
    typed --bab-* flags are added, to ``bab_group``: the pipeline CLI shares
    its BaB flags this way.
    """
    existing_options = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    # Dests _collect_backend_overrides reads. A key aliased to a differently
    # spelled explicit flag (bab_enabled -> --bab) is absent,
    # so a generated flag for it would set a dest nothing ever reads.
    read_dests = {attr for _, attr, *_ in _BACKEND_OVERRIDE_SPEC}

    def add_group(cls: type[Any], title: str, flag_prefix: str, dest_prefix: str, skip: set[str]) -> None:
        group = parser.add_argument_group(title) if bab_group is None else bab_group
        type_hints = get_type_hints(cls)
        cls_fields = {fld.name: fld for fld in fields(cls)}
        selected = cls_fields if bab_helps is None else bab_helps
        for fld in (cls_fields[name] for name in selected):
            if fld.name in skip:
                continue
            flag = f"--{flag_prefix}{fld.name.replace('_', '-')}"
            dest = f"{dest_prefix}{fld.name}"
            if dest not in read_dests or dest in _FILE_ONLY_OVERRIDES:
                continue
            field_type = type_hints.get(fld.name, fld.type)
            base = _strip_optional(field_type)
            if bab_helps is not None:
                help_text = bab_helps[fld.name]
            elif cls is BaBConfig and fld.name == "frontier_mem_safety":
                help_text = FRONTIER_MEM_HELP
            else:
                yaml_name = "gen_act_net.yaml" if dest_prefix == _BACKEND_SUBCONFIG_PREFIX["generation"] else "backend.yaml"
                help_text = f"Override config field {cls.__name__}.{fld.name} (default: from {yaml_name})"
            if flag in existing_options:
                no_flag = f"--no-{flag[2:]}"
                if base is bool and no_flag not in existing_options:
                    group.add_argument(
                        no_flag,
                        action="store_false",
                        default=None,
                        dest=dest,
                        help=help_text,
                    )
                    existing_options.add(no_flag)
                continue
            if base is bool:
                group.add_argument(
                    flag,
                    action=argparse.BooleanOptionalAction,
                    default=None,
                    dest=dest,
                    help=help_text,
                )
                existing_options.add(flag)
                existing_options.add(f"--no-{flag[2:]}")
            else:
                group.add_argument(
                    flag,
                    type=_parse_config_value(field_type),
                    default=None,
                    dest=dest,
                    help=help_text,
                )
                existing_options.add(flag)

    if bab_helps is not None:
        add_group(BaBConfig, "", "bab-", "bab_", set())
        return
    add_group(BackendConfig, "Backend Config Overrides (generated)", "", "", set(_BACKEND_SUBCONFIGS))

    # Keep BaB and dual flags first in --help, then use the registry order.
    for name in dict.fromkeys(("bab", "dual", *_BACKEND_SUBCONFIGS)):
        cls, prefix = _BACKEND_SUBCONFIGS[name]
        label = cls.__name__.removesuffix("Config")
        flag_prefix = "hz-" if name == "hybridz" else prefix.replace("_", "-")
        add_group(cls, f"{label} Config Overrides (generated)", flag_prefix, prefix, set())


def _backend_override_keys_from_dataclasses() -> set[str]:
    hints = get_type_hints(BackendConfig)
    keys: set[str] = set()
    for fld in fields(BackendConfig):
        prefix = _BACKEND_SUBCONFIG_PREFIX.get(fld.name)
        if prefix is None:
            keys.add(fld.name)
        else:
            sub_type = _strip_optional(hints.get(fld.name, fld.type))
            keys.update(f"{prefix}{sub.name}" for sub in fields(sub_type))
    return keys


# (override_key, args_attr, env_var, env_cast, cli_check)
# cli_check="user_set" for flags with non-None defaults (--device/--dtype/--registry-mode)
_BACKEND_ALIAS_OVERRIDE_SPEC: list[tuple[str, str, str | None, Any, str]] = [
    ("solver",               "solver",              "ACT_SOLVER",     None, "not_none"),
    ("device",               "device",              "ACT_DEVICE",     None, "user_set"),
    ("dtype",                "dtype",               "ACT_DTYPE",      None, "user_set"),
    ("verbose",              "verbose",             None,             None, "user_set"),
    ("bab_enabled",          "bab",                 None,             None, "not_none"),
    ("gen_output_dir",       "output",              "ACT_GEN_OUTPUT", None, "not_none"),
    ("gen_num_instances",    "num",                 "ACT_GEN_NUM",    int,  "not_none"),
    ("gen_base_seed",        "base_seed",           "ACT_GEN_SEED",   int,  "not_none"),
    ("gen_name_prefix",      "name_prefix",         None,             None, "not_none"),
    ("gen_tf_targets",       "tf_targets",          None,             None, "not_none"),
    ("gen_registry_mode",    "registry_mode",       None,             None, "user_set"),
]


def _build_backend_override_spec() -> list[tuple[str, str, str | None, Any, str]]:
    spec = list(_BACKEND_ALIAS_OVERRIDE_SPEC)
    aliased_keys = {key for key, *_ in spec}
    for key in sorted(_backend_override_keys_from_dataclasses() - aliased_keys):
        spec.append((key, key, None, None, "not_none"))
    return spec


_BACKEND_OVERRIDE_SPEC = _build_backend_override_spec()


def _collect_backend_overrides(args: Any, _user_set: Any) -> dict[str, Any]:
    """Build overrides dict from CLI flags + env vars.

    Precedence before BaB preset resolution: CLI > env > backend.yaml.
    """
    overrides: dict[str, Any] = {}
    for key, attr, env, env_cast, check in _BACKEND_OVERRIDE_SPEC:
        cli_val = getattr(args, attr, None)
        if check == "user_set":
            attr_flag = attr.replace('_', '-')
            cli_provided = _user_set(f"--{attr_flag}") or _user_set(f"--no-{attr_flag}")
        else:
            cli_provided = cli_val is not None
        if cli_provided:
            overrides[key] = cli_val
        elif env is not None and os.environ.get(env):
            overrides[key] = env_cast(os.environ[env]) if env_cast else os.environ[env]

    return overrides


def explicit_bab_fields(args: argparse.Namespace) -> set[str]:
    """BaB fields the user pinned on the command line.

    Every BaB override flag parses with ``default=None``, so a non-None value is
    proof the user typed it. A named preset must yield on exactly those fields.
    """
    bab_fields = {fld.name for fld in fields(BaBConfig)}
    prefix = _BACKEND_SUBCONFIG_PREFIX["bab"]
    destinations = {
        key.removeprefix(prefix): attr
        for key, attr, *_ in _BACKEND_OVERRIDE_SPEC
        if key.startswith(prefix) and key.removeprefix(prefix) in bab_fields
    }
    return {
        field_name
        for field_name, destination in destinations.items()
        if getattr(args, destination, None) is not None
    }


def _resolve_bab_config(
    backend_cfg: Any,
    pinned_fields: set[str],
    *,
    is_dual: bool,
) -> Any:
    """Apply the selected BaB preset below explicit CLI overrides."""
    preset_name = backend_cfg.bab_preset or ("dual" if is_dual else None)
    if preset_name is None:
        return backend_cfg.bab
    preset_values = {
        field_name: value
        for field_name, value in backend_cfg.bab_preset_values(preset_name).items()
        if field_name not in pinned_fields
    }
    return replace(backend_cfg.bab, **preset_values) if preset_values else backend_cfg.bab

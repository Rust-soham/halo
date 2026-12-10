"""The meta-device model shell the lazy loaders plan against: zero RAM, real buffers."""

from __future__ import annotations

import copy
import logging
import os
import traceback

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from transformers import PreTrainedModel
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import WeightConverter, WeightRenaming, dot_natural_key, rename_source_key
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from halo.checkpoint.reading import CheckpointWeights, resolve_checkpoint_weights
from halo.model_loading.dtype import resolve_load_dtype
from halo.model_loading.model_preparation import find_generation_config
from halo.models.attention.selection import resolve_build_attn_implementation
from halo.models.introspection.param_roles import fp32_pin_matches

logger = logging.getLogger(__name__)

# The load kwargs a config build reproduces ``from_pretrained``'s meta shell under; any other may change the shell.
_CONFIG_BUILD_KWARGS = frozenset({"attn_implementation", "revision"})

# The transformers model-build step that refuses an attention implementation the class does not
# support, on every load path; a ValueError raised under it is a config choice, not a lazy-load limit.
_ATTN_IMPLEMENTATION_CHECK = "_check_and_adjust_attn_implementation"


class MetaShellBuildError(RuntimeError):
    """A model class that cannot be built from its config on the meta device; each caller states what that blocks."""


def _resolve_remote_code_class(model_class, config, trust_remote_code: bool, revision: str | None):
    """The concrete remote-code class at the run's ``revision``. Auto dispatch against a local snapshot hits a
    transformers HF-cache-symlink bug, and unpinned the modeling file would come from ``main`` while the weights come
    from the revision."""
    auto_map = getattr(config, "auto_map", None)
    class_name = getattr(model_class, "__name__", "")
    if not (trust_remote_code and auto_map and class_name in auto_map):
        return model_class
    ref = getattr(config, "_name_or_path", None)
    if not ref or os.path.isdir(ref):
        return model_class
    try:
        return get_class_from_dynamic_module(auto_map[class_name], ref, revision=revision)
    except Exception as exc:  # best-effort; fall back to the Auto class on any failure
        logger.warning(f"Could not pre-resolve remote-code class {auto_map[class_name]!r} from {ref!r}: {exc}")
        return model_class


def _restore_checkpoint_generation_config(model: nn.Module, model_name_or_path: str, revision=None) -> None:
    """Re-read ``generation_config.json`` onto a config-only shell, whose derived one a save would write without the
    checkpoint's eos set and sampling defaults."""
    generation_config = find_generation_config(model_name_or_path, revision=revision)
    if generation_config is not None:
        model.generation_config = generation_config


def _apply_fp32_dtype_plan(model: nn.Module, dtype: torch.dtype) -> None:
    """Give a config-built shell the fp32 pins ``from_pretrained``'s dtype plan applies, which the lazy loaders read
    off the shell. Matched on meta parameters, so nothing is allocated."""
    if not isinstance(model, PreTrainedModel):
        return
    for name in fp32_pin_matches((name for name, _ in model.named_parameters()), model._get_dtype_plan(dtype)):
        param = model.get_parameter(name)
        param.data = param.data.to(torch.float32)


def _instantiate_from_config_on_meta(model_class, config, dtype, trust_remote_code: bool, **model_kwargs) -> nn.Module:
    """The shell built from the config: parameters on meta, buffers real, as not every non-persistent one can be
    recomputed later (a config-less rotary's ``inv_freq``). Only ``dtype`` and ``attn_implementation`` are forwarded,
    since ``from_config`` hands anything else to ``__init__``."""
    kwargs: dict = {"dtype": dtype}
    if "attn_implementation" in model_kwargs:
        kwargs["attn_implementation"] = resolve_build_attn_implementation(config, model_kwargs["attn_implementation"])
    dropped = sorted(set(model_kwargs) - set(kwargs))
    if dropped:
        logger.info(f"Config-only meta shell for {model_class.__name__} ignores load-only kwargs: {dropped}")
    # Auto classes take trust_remote_code and resolve the concrete class; a concrete one (already
    # resolved by _resolve_remote_code_class) would forward it to __init__ and raise.
    factory = getattr(model_class, "from_config", None)
    if factory is not None:
        kwargs["trust_remote_code"] = trust_remote_code
    else:
        factory = model_class._from_config
    try:
        with init_empty_weights(include_buffers=False):
            model = factory(config, **kwargs)
    except Exception as e:
        if isinstance(e, ValueError) and any(
            frame.name == _ATTN_IMPLEMENTATION_CHECK for frame in traceback.extract_tb(e.__traceback__)
        ):
            raise ValueError(
                f"{model_class.__name__} refuses attn_implementation={kwargs.get('attn_implementation')!r} "
                f"at model build ({type(e).__name__}: {e}), on every load path, lazy or not. Set "
                f"attn_implementation to one the architecture supports: sdpa, or eager where sdpa is the "
                f"one refused."
            ) from e
        raise MetaShellBuildError(
            f"Could not build a config-only meta-device shell for {model_class.__name__} ({type(e).__name__}: {e})."
        ) from e
    _apply_fp32_dtype_plan(model, dtype)
    return model


def build_config_meta_shell(
    model_class,
    config,
    dtype: torch.dtype,
    *,
    trust_remote_code: bool,
    revision: str | None = None,
    attn_implementation: str | None = None,
) -> nn.Module:
    """``model_class`` built from ``config`` alone on meta at ``dtype``, remote code resolved, buffers real and the fp32
    pins applied. Raises :class:`MetaShellBuildError` for a class the meta device cannot build."""
    model_class = _resolve_remote_code_class(model_class, config, trust_remote_code, revision)
    kwargs = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    return _instantiate_from_config_on_meta(
        model_class, config, resolve_load_dtype(dtype, config), trust_remote_code, **kwargs
    )


def config_only_parameter_bytes(
    model_class, config, dtype: torch.dtype, *, trust_remote_code: bool, revision: str | None = None
) -> int:
    """Bytes of the parameters ``model_class`` builds from ``config`` alone at ``dtype``, fp32 pins included: no weight
    is read. Raises :class:`MetaShellBuildError` for a class the meta device cannot build."""
    shell = build_config_meta_shell(model_class, config, dtype, trust_remote_code=trust_remote_code, revision=revision)
    return sum(p.numel() * p.element_size() for p in shell.parameters())


def _materialize_nonpersistent_buffers_from_config_twin(
    model: nn.Module, model_class, config, dtype, trust_remote_code: bool, **model_kwargs
) -> None:
    """Graft the non-persistent buffers ``device_map="meta"`` strands from a config-only twin, whose buffers are real;
    one the twin cannot supply is named by the trainer's meta-buffer gate."""
    stranded = [
        (module_name, attr)
        for module_name, module in model.named_modules()
        for attr, buf in module._buffers.items()
        if buf is not None and buf.is_meta and attr in module._non_persistent_buffers_set
    ]
    if not stranded:
        return
    twin = _instantiate_from_config_on_meta(model_class, config, dtype, trust_remote_code, **model_kwargs)
    grafted = 0
    for module_name, attr in stranded:
        source = twin.get_submodule(module_name)._buffers.get(attr)
        if source is None or source.is_meta:
            continue
        model.get_submodule(module_name)._buffers[attr] = source.detach().clone()
        grafted += 1
    logger.info(
        f"Materialized {grafted}/{len(stranded)} non-persistent buffer(s) the meta dispatch stranded, "
        f"from a config-only twin of {type(model).__name__}"
    )


def _find_config_build_weights(
    model_name_or_path: str, model_class, config, trust_remote_code: bool, model_kwargs: dict
) -> CheckpointWeights | None:
    """The checkpoint's weights when a config build reproduces ``from_pretrained(device_map="meta")``'s shell: a local
    directory holding every safetensors shard, a class transformers ships, no quantizer and no load kwarg outside
    ``_CONFIG_BUILD_KWARGS``; else ``None``."""
    if not (
        os.path.isdir(model_name_or_path)
        and not (trust_remote_code and getattr(config, "auto_map", None))
        and model_class.__module__.startswith("transformers.")
        and getattr(config, "quantization_config", None) is None
        and set(model_kwargs) <= _CONFIG_BUILD_KWARGS
    ):
        return None
    weights = resolve_checkpoint_weights(model_name_or_path)
    if not weights.shard_files or weights.absent_shard_files():
        return None
    return weights


def _replay_load_key_pass(model: PreTrainedModel, disk_keys: list[str]) -> tuple[list, set[str]]:
    """What ``from_pretrained``'s per-key pass records, replayed on the checkpoint's key names alone: the conversions
    its renaming used (its ``_weight_conversions``) and the model keys the checkpoint fills."""
    conversions = get_model_conversion_mapping(model)
    renamings = [entry for entry in conversions if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in conversions if isinstance(entry, WeightConverter)]
    pattern_to_converter = {pattern: entry for entry in converters for pattern in entry.source_patterns}
    state_dict = model.state_dict()
    loaded: set[str] = set()
    for key in sorted(disk_keys, key=dot_natural_key):
        renamed, source_pattern = rename_source_key(key, renamings, converters, model.base_model_prefix, state_dict)
        if renamed not in state_dict and key in state_dict:
            renamed, source_pattern = rename_source_key(
                key, [], [], base_model_prefix=model.base_model_prefix, meta_state_dict=state_dict
            )
        if renamed not in state_dict:
            continue
        loaded.add(renamed)
        converter = pattern_to_converter.get(source_pattern)
        if converter is not None and converter.target_patterns[0] in renamed:
            # A split (fused qkv into q, k and v) fills every target, named as its convert names them.
            first = converter.target_patterns[0]
            loaded.update(
                t for t in (renamed.replace(first, other, 1) for other in converter.target_patterns) if t in state_dict
            )
    return [entry for entry in conversions if entry.was_used()], loaded


def _build_shell_like_from_pretrained(
    model_name_or_path: str, model_class, config, dtype, trust_remote_code: bool, disk_keys: list[str], **model_kwargs
) -> nn.Module:
    """``from_pretrained(device_map="meta")``'s shell without its per-key load pass, which costs seconds on a MoE of
    thousands of expert keys and contends across ranks: persistent buffers on meta for the load to fill, the load's
    conversion record, its fresh trainable parameters, its tie, no kernels and eval mode."""
    # Built from a copy, as from_pretrained builds, so the caller's config stays as declared.
    model = _instantiate_from_config_on_meta(
        model_class, copy.deepcopy(config), dtype, trust_remote_code, **model_kwargs
    )
    # Named on the level the model holds, which an auto class may take from below the root: an external table reads
    # its directory from it.
    model.config.name_or_path = model.name_or_path = model_name_or_path
    _restore_checkpoint_generation_config(model, model_name_or_path, model_kwargs.get("revision"))
    for module in model.modules():
        for name, buffer in module._buffers.items():
            if buffer is not None and name not in module._non_persistent_buffers_set:
                module._buffers[name] = buffer.to("meta")
    model._weight_conversions, loaded = _replay_load_key_pass(model, disk_keys)
    params = dict(model.named_parameters())
    for name in loaded & params.keys():
        # The load sets each checkpoint parameter anew, trainable when floating, whatever its __init__ declared.
        module_name, _, attr = name.rpartition(".")
        param = nn.Parameter(params[name].data, requires_grad=params[name].is_floating_point())
        param._is_hf_initialized = True
        setattr(model.get_submodule(module_name), attr, param)
    model.tie_weights(missing_keys=set(model.state_dict()) - loaded, recompute_mapping=False)
    model.set_use_kernels(False, None)
    model.eval()
    return model


def instantiate_on_meta(
    model_name_or_path: str,
    model_class,
    config,
    dtype: torch.dtype | None = None,
    *,
    trust_remote_code: bool,
    config_only: bool = False,
    **model_kwargs,
) -> nn.Module:
    """Instantiate on meta at the run's ``dtype``. ``from_pretrained(device_map="meta")``'s shell (weight tying, custom
    init), built from the config with the load's record where that reproduces it; a config-only build when that fails
    (GLM4's non-Parameter attrs) or under ``config_only``, for an index naming shards this filesystem lacks (a per-node
    pipeline save)."""
    model_class = _resolve_remote_code_class(model_class, config, trust_remote_code, model_kwargs.get("revision"))
    dtype = resolve_load_dtype(dtype, config)
    if "attn_implementation" in model_kwargs:
        model_kwargs["attn_implementation"] = resolve_build_attn_implementation(
            config, model_kwargs["attn_implementation"]
        )
    weights = (
        None
        if config_only
        else _find_config_build_weights(model_name_or_path, model_class, config, trust_remote_code, model_kwargs)
    )
    if weights is not None:
        return _build_shell_like_from_pretrained(
            model_name_or_path, model_class, config, dtype, trust_remote_code, list(weights.weight_map), **model_kwargs
        )
    if not config_only:
        try:
            model = model_class.from_pretrained(
                model_name_or_path,
                device_map="meta",
                config=config,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                **model_kwargs,
            )
        except (AttributeError, ValueError) as e:
            logger.warning(
                f"from_pretrained(device_map='meta') failed for {model_class.__name__} "
                f"({type(e).__name__}: {e}); building the shell from the config alone instead."
            )
        else:
            _materialize_nonpersistent_buffers_from_config_twin(
                model, model_class, config, dtype, trust_remote_code, **model_kwargs
            )
            return model
    model = _instantiate_from_config_on_meta(model_class, config, dtype, trust_remote_code, **model_kwargs)
    _restore_checkpoint_generation_config(model, model_name_or_path, model_kwargs.get("revision"))
    return model

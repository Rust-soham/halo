"""The lazy loaders' meta shell built from the config reproduces ``from_pretrained(device_map="meta")``'s shell for
every tiny family it applies to, without the load's per-key pass; any other build keeps ``from_pretrained``."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from transformers import AutoConfig, PreTrainedModel

from halo.checkpoint.hub_layout import conversions_to_revert
from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.model_loading.lazy_safetensors import meta_shell
from halo.model_loading.lazy_safetensors.conversion_selection import family_key_mapping
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from tests.common.tiny_models import (
    TINY_DENSE_FAMILY,
    TINY_GEMMA_FAMILY,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TINY_NEMOTRON_H_NO_LATENT_FAMILY,
    TINY_UNWRAPPED_MOE_FAMILY,
    TinyFamily,
    build_tiny_family_checkpoint,
    word_level_tokenizer,
)

FAMILIES: dict[str, TinyFamily] = {
    **{name: family for name, family in TINY_MOE_FAMILIES.items() if not family.trust_remote_code},
    **{f"vlm_{name}": family for name, family in TINY_MOE_VLM_FAMILIES.items() if not family.trust_remote_code},
    "dense": TINY_DENSE_FAMILY,
    "gemma_tied": TINY_GEMMA_FAMILY,
    "mixtral_unwrapped": TINY_UNWRAPPED_MOE_FAMILY,
    "nemotron_h_no_latent": TINY_NEMOTRON_H_NO_LATENT_FAMILY,
}


def _describe_conversions(conversions) -> list:
    return [
        (
            type(entry).__name__,
            getattr(entry, "source_patterns", None),
            getattr(entry, "target_patterns", None),
            [type(op).__name__ for op in getattr(entry, "operations", None) or ()],
            getattr(entry, "scope_prefix", None),
            getattr(entry, "base_model_prefix", None),
        )
        for entry in conversions or ()
    ]


def _key_plan(model: PreTrainedModel, disk_keys: list[str]) -> tuple:
    """The lazy key plan, or the refusal both shells must raise alike."""
    try:
        disk_to_model, fanout = family_key_mapping(model, disk_keys)
    except ValueError as e:
        return ("refused", str(e))
    return disk_to_model, repr(sorted(fanout.items()))


def _shell_signature(model: PreTrainedModel, disk_keys: list[str]) -> dict:
    params = list(model.named_parameters(remove_duplicate=False))
    return {
        "class": type(model).__name__,
        "modules": [(name, type(module).__name__) for name, module in model.named_modules()],
        "params": [(n, p.dtype, tuple(p.shape), p.is_meta, p.requires_grad) for n, p in params],
        "buffers": [
            (n, b.dtype, tuple(b.shape), b.is_meta, None if b.is_meta else b.float().tolist())
            for n, b in model.named_buffers(remove_duplicate=False)
        ],
        "state_dict": sorted(model.state_dict()),
        "tied": [(a, b) for i, (a, pa) in enumerate(params) for b, pb in params[i + 1 :] if pa is pb],
        "config": model.config.to_dict(),
        "name_or_path": (model.config.name_or_path, model.name_or_path),
        "generation_config": model.generation_config.to_dict() if model.generation_config is not None else None,
        "training": model.training,
        "use_kernels": model._use_kernels,
        "weight_conversions": _describe_conversions(model._weight_conversions),
        "conversions_to_revert": _describe_conversions(conversions_to_revert(model)),
        "key_plan": _key_plan(model, disk_keys),
        "hf_initialized": sorted(n for n, p in params if getattr(p, "_is_hf_initialized", False)),
    }


def _build_both(family: TinyFamily, path: str) -> tuple[PreTrainedModel, PreTrainedModel]:
    def build() -> PreTrainedModel:
        config = AutoConfig.from_pretrained(path)
        # A config that names no checkpoint, as a text sub-config or a built one does: the shell must name it anyway.
        config.name_or_path = ""
        model = instantiate_on_meta(path, family.load_class, config, dtype=torch.bfloat16, trust_remote_code=False)
        assert model.config is not config and config.name_or_path == "", "the shell took the caller's config"
        return model

    with patch.object(meta_shell, "_find_config_build_weights", return_value=None):
        reference = build()
    with patch.object(PreTrainedModel, "from_pretrained", side_effect=AssertionError("from_pretrained ran")):
        fast = build()
    return reference, fast


@pytest.fixture(scope="module")
def tokenizer():
    return word_level_tokenizer()


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_the_config_build_reproduces_the_from_pretrained_shell(name, tokenizer, tmp_path):
    path = str(tmp_path / name)
    build_tiny_family_checkpoint(FAMILIES[name], path, tokenizer)
    disk_keys = list(resolve_checkpoint_weights(path).weight_map)
    reference, fast = _build_both(FAMILIES[name], path)
    expected, got = _shell_signature(reference, disk_keys), _shell_signature(fast, disk_keys)
    assert [field for field in expected if expected[field] != got[field]] == []


@pytest.mark.parametrize(
    "ineligible",
    [
        {"model_kwargs": {"use_kernels": False}},
        {"quantization_config": {"quant_method": "fp8"}},
        {"remote": True},
        {"hub_id": True},
        {"missing_shard": True},
    ],
    ids=lambda case: next(iter(case)),
)
def test_a_build_the_config_cannot_reproduce_keeps_from_pretrained(ineligible, tokenizer, tmp_path):
    path = tmp_path / "dense"
    build_tiny_family_checkpoint(TINY_DENSE_FAMILY, str(path), tokenizer)
    config = AutoConfig.from_pretrained(path)
    if "quantization_config" in ineligible:
        config.quantization_config = ineligible["quantization_config"]
    if "remote" in ineligible:
        config.auto_map = {"AutoModelForCausalLM": "modeling.Model"}
    if "missing_shard" in ineligible:
        next(path.glob("*.safetensors")).unlink()
    model_path = "org/not-a-local-dir" if "hub_id" in ineligible else str(path)
    found = meta_shell._find_config_build_weights(
        model_path,
        TINY_DENSE_FAMILY.load_class,
        config,
        "remote" in ineligible,
        ineligible.get("model_kwargs", {}),
    )
    assert found is None


def test_the_config_build_skips_the_per_key_load_pass(tokenizer, tmp_path):
    path = Path(tmp_path / "qwen3_moe")
    build_tiny_family_checkpoint(TINY_MOE_FAMILIES["qwen3_moe"], str(path), tokenizer)
    config = AutoConfig.from_pretrained(path)
    with patch.object(PreTrainedModel, "from_pretrained", side_effect=AssertionError("from_pretrained ran")):
        model = instantiate_on_meta(
            str(path), TINY_MOE_FAMILIES["qwen3_moe"].load_class, config, trust_remote_code=False
        )
    assert all(param.is_meta for param in model.parameters())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

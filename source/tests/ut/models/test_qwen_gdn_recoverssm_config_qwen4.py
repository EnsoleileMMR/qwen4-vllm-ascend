# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Qwen4 cases extracted from models/test_qwen_gdn_recoverssm_config.py
import runpy
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
import pytest
import torch


helpers = runpy.run_path(str(Path(__file__).parents[3] / "vllm_ascend/models/qwen_gdn_recoverssm.py"))


def make_config():
    return NS(
        model_config=NS(
            dtype=torch.bfloat16,
            hf_text_config=NS(
                model_type="qwen3_5_moe_text",
                linear_num_key_heads=16,
                linear_num_value_heads=32,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
        ),
        speculative_config=NS(method="mtp", num_speculative_tokens=4),
        cache_config=NS(
            use_replayssm=True,
            enable_prefix_caching=False,
            mamba_ssm_cache_dtype="auto",
            mamba_cache_dtype="auto",
        ),
        mamba_config=NS(enable_stochastic_rounding=False),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize(
    ("architecture", "model_type", "enabled"),
    [
        ("Qwen4ExpForCausalLM", "qwen4_exp_text", True),
        ("Qwen4ExpForConditionalGeneration", "qwen4_exp_text", False),
        ("Qwen4MoeForConditionalGeneration", "qwen4_moe_text", True),
    ],
)
def test_qwen4exp_descriptors_and_selector_boundaries(architecture, model_type, enabled):
    from vllm_ascend.models.qwen4_exp.model import AscendQwen4ExpForCausalLM, AscendQwen4ExpForConditionalGeneration

    config = make_config()
    config.model_config.hf_config = NS(architectures=[architecture])
    config.model_config.hf_text_config.model_type = model_type
    config.cache_config.use_replayssm = enabled
    cls: Any = (
        AscendQwen4ExpForCausalLM if architecture.endswith("ForCausalLM") else AscendQwen4ExpForConditionalGeneration
    )
    expected = helpers["gdn_mamba_state_shape_from_config"](config)
    assert helpers["is_qwen4_exp_gdn_model"](config) is True
    assert cls.get_mamba_state_shape_from_config(config) == expected and len(expected) == (3 if enabled else 2)
    assert cls.get_mamba_state_dtype_from_config(config) == helpers["gdn_mamba_state_dtype_from_config"](config)

    # Non-Qwen4 and draft configs must not match Qwen4 GDN selector.
    config.model_config.hf_config = NS(architectures=["Qwen3_5ForCausalLM"])
    assert not helpers["is_qwen4_exp_gdn_model"](config)
    config.model_config.hf_config = NS(architectures=[architecture])
    config.speculative_config.draft_model_config = config.model_config
    assert not helpers["is_qwen4_exp_gdn_model"](config)


def test_internal_qwen4_mtp_config_has_private_non_recovery_cache(monkeypatch):
    from vllm.config import CacheConfig

    from vllm_ascend.models.qwen4_exp import mtp as qwen4_mtp

    cache = CacheConfig(use_replayssm=True)
    cache.use_kda_recoverssm = True
    draft_model = NS(architectures=["Qwen4ExpMTP"], hf_text_config=NS(model_type="qwen4_exp_mtp"), max_model_len=4096)
    target_model = NS(
        architectures=["Qwen4ExpForCausalLM"],
        hf_text_config=NS(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
        max_model_len=4096,
    )
    target_cfg = NS(
        cache_config=cache,
        model_config=target_model,
        speculative_config=NS(draft_model_config=draft_model, target_model_config=target_model),
        quant_config=None,
    )
    monkeypatch.setattr(
        qwen4_mtp,
        "_upstream_make_draft_vllm_config",
        lambda cfg, start, *rest: NS(cache_config=cfg.cache_config, quant_config=None),
    )
    draft_cfg = qwen4_mtp._make_draft_vllm_config(target_cfg, 36)
    assert draft_cfg.cache_config is not cache
    assert not draft_cfg.cache_config.use_replayssm and not draft_cfg.cache_config.use_kda_recoverssm
    assert target_cfg.cache_config is cache and cache.use_replayssm and cache.use_kda_recoverssm

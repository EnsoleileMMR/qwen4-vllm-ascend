# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Qwen4 cases extracted from patch/platform/test_patch_engram_config.py
from types import SimpleNamespace
import pytest


@pytest.fixture
def engram_config():
    config_module = pytest.importorskip("vllm.config.engram")
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM", hf_text_config=SimpleNamespace(engram_layer_ids=[1])
        ),
        speculative_config=None,
        engram_config=config_module.EngramConfig(cpu_offload=True, dp_shared_memory=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            data_parallel_size=4,
            data_parallel_size_local=2,
            nnodes=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            use_ubatching=False,
        ),
        load_config=SimpleNamespace(load_format="safetensors"),
    )


@pytest.mark.parametrize("architecture", ["Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"])
def test_qwen4_ple_resolution_and_validation_on_npu(engram_config, architecture):
    from vllm.config import EngramConfig, VllmConfig

    from vllm_ascend.platform import _validate_engram_config

    config = engram_config
    config.model_config = SimpleNamespace(
        architecture=architecture,
        hf_text_config=SimpleNamespace(ple_layer_ids=[2]),
    )
    config.engram_config = None

    VllmConfig._resolve_and_verify_engram_config(config)
    _validate_engram_config(config)
    assert type(config.engram_config) is EngramConfig
    assert config.engram_config.cpu_offload is True
    assert config.engram_config.dp_shared_memory is True


def test_qwen4_moe_ple_limits(engram_config):
    from vllm.config import EngramConfig

    from vllm_ascend.platform import _validate_engram_config

    config = engram_config
    config.model_config = SimpleNamespace(
        architecture="Qwen4MoeForConditionalGeneration",
        hf_text_config=SimpleNamespace(ple_layer_ids=[2]),
    )

    config.engram_config = EngramConfig(cpu_offload=True, disk_offload=True)
    with pytest.raises(ValueError, match="disk offload"):
        _validate_engram_config(config)

    config.engram_config = EngramConfig(cpu_offload=True, embedding_across_dp=True)
    with pytest.raises(ValueError, match="ETP=TP without THP"):
        _validate_engram_config(config)

    config.engram_config = EngramConfig(cpu_offload=True, dp_shared_memory=False, use_thp=True)
    with pytest.raises(ValueError, match="ETP=TP without THP"):
        _validate_engram_config(config)

    config.model_config.hf_text_config.ple_layer_ids = []
    config.engram_config = EngramConfig(cpu_offload=True)
    with pytest.raises(ValueError, match="non-empty n-gram"):
        config.engram_config.verify_model_config(config.model_config)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Qwen4 cases extracted from model_executor/warmup/test_gdn_prepare.py
import inspect
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba import mamba_mixer2
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.v1.kv_cache_interface import MambaSpec
from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.attention import gdn
from vllm_ascend.attention import gdn_attn_builder as builders
from vllm_ascend.ops import head_parallel
from vllm_ascend.ops.triton.fla import fused_gdn_prepare as ops


def layer(tp=2, maximum=4096, dtype=torch.bfloat16, ba_dtype=None):
    config = make_mock_vllm_config(dtype=dtype, max_num_batched_tokens=maximum)
    config.model_config.max_model_len = 32768
    config.model_config.get_num_attention_heads = lambda _: 32 // tp
    config.cache_config = SimpleNamespace(enable_prefix_caching=False, mamba_cache_mode="none", use_replayssm=False)
    config.num_hash_lookahead_tokens = 0
    config.num_speculative_tokens = 0
    config.num_spec_tokens_for_verification = 0
    config.additional_config = None
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.compilation_config.max_cudagraph_capture_size = None
    return Mock(
        spec=QwenGatedDeltaNetAttention,
        vllm_config=config,
        key_dim=2048,
        value_dim=4096,
        num_v_heads=32,
        head_v_dim=128,
        tp_size=tp,
        gqa_interleaved_layout=False,
        in_proj_ba=SimpleNamespace(params_dtype=ba_dtype or dtype),
        out_proj=SimpleNamespace(),
        get_kv_cache_checkpoint_alignment=Mock(return_value=None),
    )


def descriptor(tp=2, maximum=4096, dtype=torch.bfloat16, ba_dtype=None):
    return ops.GdnPrepareWarmupDescriptor(
        width=8192 // tp,
        heads=32 // tp,
        dim=128,
        dtype=dtype,
        ba_dtype=ba_dtype or dtype,
        max_tokens=maximum,
    )


def worker_for_layers(*layers):
    config = layers[0].vllm_config
    config.compilation_config.static_forward_context = {str(i): model for i, model in enumerate(layers)}
    registry = make_registry(config)
    return SimpleNamespace(vllm_config=config, model_runner=SimpleNamespace(jit_warmup_registry=registry)), registry


def build_metadata(config, names, builder_cls=builders.AscendGDNAttentionMetadataBuilder):
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,))
    return builder_cls(spec, names, config, torch.device("cpu"))


def registered_descriptor(model):
    """Observe the descriptor passed by the real metadata builder."""
    worker, registry = worker_for_layers(model)
    with patch.object(ops, "register_gdn_prepare_warmup") as register, registry.activate():
        build_metadata(worker.vllm_config, ["0"])
    if not register.called:
        return None
    register.assert_called_once()
    return register.call_args.args[0]


def assert_compile_metadata_matches_runtime_launches(owner, keys, tokens_to_check=(1, 4, 16, 17, 1024, 8192, 8193)):
    kernel = Mock()
    # CPU-only environments can leave @triton.jit as a plain Python function.
    source_kernel = ops.fused_gdn_prepare_kernel
    kernel.arg_names = list(inspect.signature(getattr(source_kernel, "fn", source_kernel)).parameters)
    kernel.__getitem__ = Mock(return_value=Mock())
    owner.kernel = kernel
    with patch.object(torch, "empty", side_effect=AssertionError("warmup must not allocate payloads")):
        for key in keys:
            inputs = owner.warmup_inputs(key)
            assert isinstance(inputs["mixed_qkvz"], TritonWarmupTensor)
            owner.compile(key)
    kernel.__getitem__.assert_not_called()
    assert kernel.warmup.call_count == len(keys)
    compile_fields = (
        "QKVZ_ROW_STRIDE",
        "BA_ROW_STRIDE",
        "QKV_WIDTH",
        "BA_WIDTH",
        "CORE_WIDTH",
        "BLOCK_ROWS",
        "BLOCK_COLS",
        "BLOCK_CORE",
        "BLOCK_HEADS",
    )

    def bound(call):
        return dict(zip(kernel.arg_names, call.args)) | call.kwargs

    warmed = {tuple(bound(c)[n] for n in compile_fields) for c in kernel.warmup.call_args_list}
    for tokens in tokens_to_check:
        inputs = owner.warmup_inputs(keys[0])
        inputs["num_tokens"] = tokens
        owner(**inputs)
        launch = bound(kernel.__getitem__.return_value.call_args)
        assert tuple(launch[n] for n in compile_fields) in warmed
        assert launch["num_tokens"] == tokens


@pytest.mark.parametrize("tp,pcp,model_type", [(1, 2, "qwen4_exp"), (2, 4, "qwen4_exp_text")])
def test_qwen4_pcp_registers_final_layout_and_matches_runtime_launches(tp, pcp, model_type, monkeypatch):
    model = layer(tp=tp, maximum=4096)
    model.vllm_config.model_config.hf_text_config.model_type = model_type
    parallel = model.vllm_config.parallel_config
    parallel.tensor_parallel_size = tp
    parallel.prefill_context_parallel_size = pcp
    # Capture sizes, followed by PCP gathering, make the four-row tile reachable.
    model.vllm_config.compilation_config.cudagraph_capture_sizes = [8192]
    model.prefix = "model.layers.0.linear_attn"
    model.hidden_size = 128
    model.conv_kernel_size = 4
    model.quant_config = None
    model.dt_bias = torch.zeros(32)
    model.A_log = torch.zeros(32)
    model.out_proj.reduce_results = True
    owner = ops.GdnPrepareKernel()
    worker, registry = worker_for_layers(model)

    def projection(*args, **kwargs):
        return SimpleNamespace(
            weight=SimpleNamespace(data=torch.empty(1, 1)),
            params_dtype=torch.bfloat16,
            pcp_group=SimpleNamespace(world_size=pcp),
        )

    monkeypatch.setattr(head_parallel, "get_head_parallel_size", lambda _: tp * pcp)
    monkeypatch.setattr(head_parallel, "get_head_parallel_rank", lambda: 0)
    for name in ("HeadParallelColumnLinear", "HeadParallelMergedColumnLinear", "HeadParallelRowLinear"):
        monkeypatch.setattr(head_parallel, name, projection)
    monkeypatch.setattr(mamba_mixer2, "mamba_v2_sharded_weight_loader", lambda *args: Mock())
    monkeypatch.setattr(gdn, "initialize_packed_conv_weight", Mock())
    monkeypatch.setattr(ops, "_GDN_PREPARE_KERNEL", owner)
    monkeypatch.setattr("vllm_ascend.ops.recurrent_pcp.get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    with registry.activate():
        assert len(registry) == 0
        gdn.shard_gdn_heads_over_pcp(model, parallel)
        assert len(registry) == 0
    # KV-cache initialization constructs the PCP builder after model loading.
    with registry.activate():
        build_metadata(worker.vllm_config, ["0"], builders.AscendGDNPCPMetadataBuilder)
    assert len(registry) == 1
    final_descriptor = descriptor(tp=tp * pcp, maximum=8192 * pcp)
    assert registry._registrations[owner] == [((final_descriptor,), {})]
    registered_descriptor = registry._registrations[owner][0][0][0]
    keys = owner.get_warmup_keys(registered_descriptor)
    assert {key.width for key in keys} == {8192 // (tp * pcp)}
    assert {key.heads for key in keys} == {32 // (tp * pcp)}
    gathered_counts = (pcp, 4 * pcp, 16 * pcp, 1024 * pcp, 8192, 8193, 8192 * pcp)
    assert_compile_metadata_matches_runtime_launches(owner, keys, gathered_counts)

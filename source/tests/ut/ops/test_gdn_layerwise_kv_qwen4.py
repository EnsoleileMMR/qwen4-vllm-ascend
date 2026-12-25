# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Qwen4 cases extracted from ops/test_gdn_layerwise_kv.py
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import torch
from torch import nn
from vllm.forward_context import ForwardContext, override_forward_context
from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention, _pack_conv_weights, initialize_packed_conv_weight
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops import recurrent_pcp
from vllm_ascend.ops.head_parallel import HeadParallelRowLinear


class _Linear(nn.Module):
    def __init__(self, output_size: int):
        super().__init__()
        self.output_size = output_size

    def forward(self, hidden_states: torch.Tensor):
        return hidden_states[:, : self.output_size], None


class _Norm(nn.Module):
    def forward(self, hidden_states: torch.Tensor, z: torch.Tensor):
        del z
        return hidden_states

    def forward_oot(
        self,
        hidden_states: torch.Tensor,
        z: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        del z
        out.copy_(hidden_states)
        return out


class _OutputProjection(nn.Module):
    def forward(self, hidden_states: torch.Tensor):
        return hidden_states, None


class _GDNForwardWrapper(nn.Module):
    forward = AscendGatedDeltaNetAttention.forward
    _forward_core = AscendGatedDeltaNetAttention._forward_core
    _split_ba_for_tp = AscendGatedDeltaNetAttention._split_ba_for_tp

    def __init__(self):
        super().__init__()
        self.in_proj_qkv = _Linear(2)
        self.in_proj_ba = _Linear(2)
        self.in_proj_z = _Linear(2)
        self.norm = _Norm()
        self.out_proj = _OutputProjection()
        self.conv1d = nn.Conv1d(1, 2, kernel_size=2)
        self.model_config = SimpleNamespace(dtype=self.conv1d.weight.dtype)
        initialize_packed_conv_weight(self)
        _pack_conv_weights(self.conv1d)
        self.num_k_heads = 1
        self.num_v_heads = 1
        self.tp_size = 1
        self.head_k_dim = 2
        self.head_v_dim = 2
        self.activation = None
        self.register_buffer("A_log", torch.zeros(1))
        self.register_buffer("dt_bias", torch.zeros(1))
        self.register_buffer("conv_state", torch.zeros(1, 1, 2))
        self.register_buffer("ssm_state", torch.zeros(1, 1, 2, 2))
        self.prefix = "layers.0.linear_attn"

    @property
    def kv_cache(self):
        return self.conv_state, self.ssm_state

    def split_ba(self, ba: torch.Tensor):
        # Avoid torch.chunk: torch-npu's aten.split fallback conflicts with
        # PyTorch's decomposition check when CI is set.
        midpoint = ba.shape[-1] // 2
        return ba[..., :midpoint], ba[..., midpoint:]

    def rearrange_mixed_qkv(self, mixed_qkv: torch.Tensor | None):
        if mixed_qkv is None:
            return None, None, None
        projected = mixed_qkv.reshape(1, mixed_qkv.shape[0], 1, 2)
        return projected, projected, projected


@pytest.mark.parametrize("metadata", [None, [{}, {}], SimpleNamespace()], ids=["none", "microbatches", "single-object"])
def test_a2_qwen4_decoder_scatters_without_layer_metadata(monkeypatch, metadata):
    from vllm_ascend.models.qwen4_exp import model as qwen4

    hidden = torch.ones(4, 2)
    scatter = Mock(return_value=hidden[:2])
    monkeypatch.setattr(qwen4, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    monkeypatch.setattr(qwen4, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(qwen4, "sp_reduce_scatter", scatter)

    context = ForwardContext(no_compile_layers={}, attn_metadata=metadata, slot_mapping={})
    with override_forward_context(context):
        result = qwen4._qwen4_exp_sp_reduce_scatter(hidden)

    scatter.assert_called_once_with(hidden)
    assert result is scatter.return_value


@pytest.mark.parametrize(
    ("local_tokens", "pcp_padding"),
    [
        pytest.param(3, 0, id="three-real-tokens-per-pcp-rank"),
        pytest.param(3, 1, id="three-slots-with-pcp-padding"),
        pytest.param(4, 1, id="four-aligned-slots"),
    ],
)
@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_qwen4_decoder_scatter_matches_pcp_and_tp_token_ownership(local_tokens, pcp_padding, device, monkeypatch):
    from vllm_ascend.models.common.ops import sequence_parallel
    from vllm_ascend.models.qwen4_exp import model as qwen4

    # Alternate logical token ownership between the PCP ranks. The combined
    # extent is divisible by four even for three local tokens.
    tokens = 2 * local_tokens - pcp_padding
    owners = (torch.arange(0, tokens, 2), torch.arange(1, tokens, 2))
    restore = torch.empty(tokens, dtype=torch.long)
    gathered = torch.full((2 * local_tokens, 8), -99.0)
    for pcp_rank, indices in enumerate(owners):
        physical = pcp_rank * local_tokens + torch.arange(indices.numel())
        restore[indices] = physical
        gathered[physical] = (indices.float() + 1)[:, None]

    def masked_select(values, indices, valid):
        return torch.where(valid.reshape(-1, *([1] * (values.ndim - 1))), values.index_select(0, indices), 0)

    def packed_core(qkvz, _ba, out, *_):
        out.copy_(qkvz[:, :2].reshape_as(out))

    def packed_norm_scatter(qkvz, _ba, _out, scatter_out, indices, mask, *_):
        scatter_out.copy_(masked_select(qkvz[:, :2], indices, mask).reshape_as(scatter_out))

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(recurrent_pcp, "pcp_index_mask", masked_select)
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", recurrent_pcp.pcp_gather_tokens)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", packed_core)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", packed_norm_scatter)
    monkeypatch.setattr(qwen4, "get_ascend_device_type", lambda: device)
    monkeypatch.setattr(qwen4.upstream_model, "sp_reduce_scatter", qwen4._qwen4_exp_sp_reduce_scatter)
    monkeypatch.setattr(sequence_parallel, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.ops.vllm, "ascend_sp_reduce_scatter_impl", sequence_parallel._ascend_sp_reduce_scatter_impl
    )
    shard_size = (local_tokens + 1) // 2
    for pcp_rank, indices in enumerate(owners):
        builder = SimpleNamespace(
            pcp_size=2,
            pcp_rank=pcp_rank,
            head_parallel_size=4,
            _pcp_restore_idx=torch.zeros(8, dtype=torch.long),
            _pcp_restore_mask=torch.zeros(8, dtype=torch.bool),
            _pcp_local_idx=torch.zeros(4, dtype=torch.long),
            _pcp_local_mask=torch.zeros(4, dtype=torch.bool),
            _pcp_scatter_idx=torch.zeros(8, dtype=torch.long),
            _pcp_scatter_mask=torch.zeros(8, dtype=torch.bool),
            _pcp_logical_idx=torch.arange(8),
        )
        metadata = recurrent_pcp.PCPRecurrentMetadataBuilderMixin._attach_pcp(
            builder,
            SimpleNamespace(),
            SimpleNamespace(
                local_num_tokens=local_tokens,
                global_batch=SimpleNamespace(num_tokens=tokens),
                hidden_restore_idx=restore,
                local_token_indices=indices,
            ),
        )
        expected_local = torch.zeros(2 * shard_size, 2)
        expected_local[: indices.numel()] = (4 * (indices.float() + 1))[:, None]
        for tp_rank in range(2):
            group_rank = pcp_rank * 2 + tp_rank
            pcp = SimpleNamespace(
                world_size=2,
                all_gather=Mock(return_value=gathered),
                all_reduce=Mock(side_effect=lambda value: value * 2),
            )
            tp = SimpleNamespace(world_size=2, device_communicator=None)
            local_hidden = gathered[pcp_rank * local_tokens : (pcp_rank + 1) * local_tokens]
            monkeypatch.setattr(qwen4.upstream_model, "sp_all_gather", Mock(return_value=local_hidden))
            monkeypatch.setattr(qwen4, "get_pcp_group", Mock(return_value=pcp))
            monkeypatch.setattr(qwen4, "get_tp_group", Mock(return_value=tp))
            monkeypatch.setattr(recurrent_pcp, "get_pcp_group", Mock(return_value=pcp))
            monkeypatch.setattr(sequence_parallel, "get_tp_group", Mock(return_value=tp))

            def decoder_scatter(value, dim, rank=tp_rank):
                assert dim == 0
                assert value.shape[0] == 2 * shard_size
                assert torch.count_nonzero(value[local_tokens:]) == 0
                return value[rank * shard_size : (rank + 1) * shard_size] * 2

            tp_scatter = Mock(side_effect=decoder_scatter)
            monkeypatch.setattr(sequence_parallel, "tensor_model_parallel_reduce_scatter", tp_scatter)
            combined_scatter = Mock(
                side_effect=lambda value, dim, rank=group_rank: value[rank * shard_size : (rank + 1) * shard_size] * 4
            )
            pcp_select = Mock(wraps=recurrent_pcp.pcp_scatter_tokens)
            monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", pcp_select)
            communication = Mock()
            communication.attach_mock(pcp.all_gather, "pcp_all_gather")
            communication.attach_mock(pcp.all_reduce, "pcp_all_reduce")
            communication.attach_mock(pcp_select, "pcp_select")
            communication.attach_mock(tp_scatter, "decoder_tp_scatter")
            communication.attach_mock(combined_scatter, "combined_reduce_scatter")
            projection = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
            nn.Module.__init__(projection)
            projection.input_is_parallel = projection.return_bias = True
            projection.reduce_results = projection.skip_bias_add = False
            projection.bias = None
            projection.tp_rank = tp_rank * 2 + pcp_rank
            projection.pcp_group = pcp
            projection.tp_group = tp
            projection.head_parallel_group = SimpleNamespace(world_size=4, reduce_scatter=combined_scatter)
            projection.quant_method = SimpleNamespace(apply=lambda _layer, value, _bias: value)

            attention = _GDNForwardWrapper()
            del attention.in_proj_qkv
            attention.in_proj_qkvz = _Linear(8)
            attention.gqa_interleaved_layout = False
            attention.use_packed_gdn = True
            attention.out_proj = projection
            decoder = SimpleNamespace(
                ple=None,
                use_hc_sequence_parallel=True,
                use_sequence_parallel=True,
                layer_type="linear_attention",
                linear_attn=attention,
                attn_hyper_connection=SimpleNamespace(mix=lambda value: (value, value, None)),
                mlp_hyper_connection=SimpleNamespace(combine_and_mix=lambda value, out, _: (value, out, None)),
                mlp=lambda value, **_: value,
            )
            context = ForwardContext(no_compile_layers={}, attn_metadata={attention.prefix: metadata}, slot_mapping={})
            with override_forward_context(context):
                _, output, _ = qwen4.upstream_model.Qwen4ExpDecoderLayer.forward(
                    decoder,
                    torch.zeros(shard_size, 8),
                    None,
                    None,
                    torch.arange(local_tokens),
                    input_ids=None,
                    query_start_loc=None,
                    ngram_context=None,
                )

            torch.testing.assert_close(output, expected_local[tp_rank * shard_size : (tp_rank + 1) * shard_size])
            if local_tokens == 3:
                expected_calls = ["pcp_all_gather", "pcp_all_reduce", "pcp_select", "decoder_tp_scatter"]
            else:
                expected_calls = ["pcp_all_gather", "combined_reduce_scatter"]
            assert [entry[0] for entry in communication.mock_calls] == expected_calls

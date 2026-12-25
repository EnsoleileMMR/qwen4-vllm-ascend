# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import math
from copy import copy
import torch
from torch import nn
from vllm.config import CacheConfig
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.kimi_k3.amd.linear import KimiMLAAttention as UpstreamKimiMLAAttention
from vllm_ascend.attention.utils import mark_fused_preprocess_weights
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig


def store_mla_draft_context_kv(
    layers: nn.ModuleList,
    context_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slot_mapping: torch.Tensor | list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None,
) -> None:
    """Project draft context during profiling and write the selected layers once KV cache is bound."""
    for layer_idx, layer in enumerate(layers):
        if isinstance(slot_mapping, (list, tuple)):
            slots = slot_mapping[layer_idx]
            if slots is None:
                continue
        else:
            slots = slot_mapping
        attn = layer.self_attn
        if slots is not None:
            cache = attn.kv_cache
            if isinstance(cache, torch.Tensor):
                rank = attn.impl.kv_lora_rank
                assert rank is not None
                cache = (cache[..., :rank], cache[..., rank:])
            if attn.impl._cache_requires_prolog_v3_writer(cache):
                attn.impl.exec_context_kv_prolog_v3(context_states, cos, sin, cache, slots)
                continue

        assert attn.fused_qkv_a_proj is not None and attn.q_lora_rank is not None
        qkv_lora = attn.fused_qkv_a_proj(context_states)[0]
        kv_no_split = qkv_lora[..., attn.q_lora_rank :].contiguous()
        if slots is not None:
            attn.impl.exec_kv_prefill(kv_no_split, cos, sin, cache, slots, return_bf16_kv=False)


class AscendKimiMLAAttention(UpstreamKimiMLAAttention):
    """Extend vLLM's generic Kimi MLA only for DSpark RoPE metadata."""

    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        use_output_gate: bool,
        use_rope: bool,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        non_causal_multi_token_decode: bool = False,
        disable_mlapo: bool = False,
    ) -> None:
        upstream_config = copy(config)
        split_output_gate = (
            use_output_gate
            and q_lora_rank is not None
            and isinstance(quant_config, AscendModelSlimConfig)
            and quant_config.uses_mixed_draft_projection(prefix)
        )
        # vLLM 0.33 fuses the gate into Q/KV. ModelSlim checkpoints can keep
        # this gate FLOAT while Q/KV are INT8; one packed quant method would
        # silently cast the gate and leave its quantization scales unloaded.
        upstream_config.mla_use_output_gate = use_output_gate and not split_output_gate
        super().__init__(
            config=upstream_config,
            hidden_size=hidden_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            use_nope=True,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        attention_layer = self._attention_layer
        if split_output_gate:
            self.g_proj = ColumnParallelLinear(
                hidden_size,
                num_heads * v_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )
            self.use_output_gate = True
            attention_layer.impl.g_proj = self.g_proj
            attention_layer.impl.use_output_gate = True
        if disable_mlapo:
            attention_layer.impl.enable_mlapo = False
            mark_fused_preprocess_weights(attention_layer.impl)
        if not use_rope and not non_causal_multi_token_decode:
            return

        rotary_emb = None
        if use_rope:
            rope_parameters = dict(config.rope_parameters)
            if rope_parameters["rope_type"] != "default":
                rope_parameters["rope_type"] = (
                    "deepseek_yarn" if rope_parameters.get("apply_yarn_scaling", True) else "deepseek_llama_scaling"
                )
            rotary_emb = get_rope(
                qk_rope_head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=rope_parameters,
                is_neox_style=False,
            )
            if rope_parameters["rope_type"] == "deepseek_yarn":
                scaling_factor = float(rope_parameters["factor"])
                mscale_all_dim = float(rope_parameters.get("mscale_all_dim", 0.0))
                if scaling_factor > 1 and mscale_all_dim:
                    mscale = 0.1 * mscale_all_dim * math.log(scaling_factor) + 1.0
                    self.scaling *= mscale * mscale

        # The upstream Kimi module has already constructed the platform-
        # registered MLA wrapper, including all projections and weight loaders.
        # Configure that existing Ascend attention layer for DSpark instead of
        # constructing and registering a second wrapper with the same prefix.
        attention_layer.scale = self.scaling
        attention_layer.non_causal_multi_token_decode = non_causal_multi_token_decode
        attention_layer.impl.scale = float(self.scaling)
        attention_layer.impl.rotary_emb = rotary_emb
        attention_layer.impl.use_mla_rope = use_rope

    @property
    def _attention_layer(self):
        return self.mla_attn.mla_attn

    @property
    def is_vl_first_layer(self) -> bool:
        return self.mla_attn.is_vl_first_layer

    @property
    def layer_name(self) -> str:
        return self._attention_layer.layer_name

    @property
    def impl(self):
        return self._attention_layer.impl

    @property
    def kv_cache(self):
        return self._attention_layer.kv_cache

    @kv_cache.setter
    def kv_cache(self, value):
        # Upstream clear_layer_kv_caches() assigns layer.kv_cache on teardown.
        self._attention_layer.kv_cache = value

    @property
    def kv_cache_dtype(self):
        return self._attention_layer.kv_cache_dtype

    @property
    def _k_scale(self):
        return self._attention_layer._k_scale

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states)


_DSA_GATE_COMM_STREAMS: dict[torch.device, torch.npu.Stream] = {}



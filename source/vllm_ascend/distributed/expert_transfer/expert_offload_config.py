# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig, ExpertOffloadConfig


def validate_expert_offload_layer(expert_offload_config: ExpertOffloadConfig, num_experts: int, top_k: int) -> None:
    if not expert_offload_config.enabled:
        return
    num_device_experts = expert_offload_config.num_device_experts
    if num_device_experts is None or not top_k <= num_device_experts < num_experts:
        raise ValueError(
            "expert offload requires top_k <= num_device_experts < num_experts; "
            f"got top_k={top_k}, slots={num_device_experts}, experts={num_experts}"
        )


def validate_expert_offload_config(
    expert_offload_config: ExpertOffloadConfig, vllm_config: VllmConfig, ascend_config: AscendConfig
) -> None:
    if not expert_offload_config.enabled:
        return
    if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
        raise ValueError("expert offload currently requires Ascend 950 (A5) hardware")
    if not vllm_config.model_config.enforce_eager:
        from vllm.config.compilation import CompilationMode, CUDAGraphMode

        compilation_config = vllm_config.compilation_config
        if compilation_config.mode != CompilationMode.NONE or compilation_config.cudagraph_mode not in (
            CUDAGraphMode.NONE,
            CUDAGraphMode.FULL_DECODE_ONLY,
        ):
            raise ValueError(
                "expert offload graph requires compilation mode=NONE and cudagraph_mode=FULL_DECODE_ONLY "
                "(or NONE for eager); compiled/piecewise and mixed graphs are unsupported"
            )
    if vllm_config.model_config.enable_sleep_mode:
        raise ValueError(
            "expert offload has no sleep/wake protocol for resident slots and graph buffers; disable sleep mode"
        )
    parallel_config = vllm_config.parallel_config
    for name in (
        "tensor_parallel_size",
        "data_parallel_size",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel_config, name) != 1:
            raise ValueError(f"expert offload uses worker-local expert ownership and requires {name}=1")
    conflicts = {
        "enable_expert_parallel": "expert slots do not implement distributed expert ownership",
        "enable_eplb": "external expert remapping is not coordinated with the residency map",
        "enable_dbo": "overlapping forwards cannot share the serialized expert pool",
    }
    for name, reason in conflicts.items():
        if getattr(parallel_config, name, False):
            raise ValueError(f"expert offload does not support {name}: {reason}; disable {name}")
    for name, reason in {
        "lora_config": "LoRA composition with prepared expert weights is not implemented",
        "kv_transfer_config": "split-worker loading and offload lifecycle coordination is not implemented",
    }.items():
        if getattr(vllm_config, name, None) is not None:
            raise ValueError(f"expert offload does not support {name}: {reason}; remove {name}")
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None:
        raise ValueError("Qwen4 expert offload cannot be combined with speculative decoding.")
    weight_offload_config = vllm_config.offload_config
    if weight_offload_config.uva.cpu_offload_gb or weight_offload_config.prefetch.offload_group_size:
        raise ValueError("expert offload cannot be combined with generic CPU weight offload")
    if str(vllm_config.load_config.load_format) not in ("auto", "safetensors", "pt"):
        raise ValueError(
            "expert offload requires per-expert checkpoint loading and completeness tracking; "
            "use auto, safetensors, or pt checkpoint loading"
        )
    for name in ("mix_placement", "enable_force_eplb", "enable_fused_mc2", "multistream_overlap_shared_expert"):
        if getattr(ascend_config, name):
            raise ValueError(f"expert offload has no slot/pool integration for {name}; disable {name}")
    if ascend_config.rl_config.enabled:
        raise ValueError("expert offload cannot rebuild prepared host bytes and graphs during RL weight reloading")


# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""JIT kernel warmup orchestration on Ascend NPU.

Kernels register themselves declaratively (Ascend Triton or TileLang
wrappers) into the upstream ``JitWarmupRegistry`` during model runner
construction; this module expands those registrations and compiles every
kernel/key pair once, before ACL graph capture.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.tilelang import HAS_TILELANG

if TYPE_CHECKING:
    from vllm_ascend.worker.worker import NPUWorker


def _register_dcp_warmup(worker: NPUWorker) -> None:
    """Bind target and draft attention owners after their group/layout setup."""
    from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl
    from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl
    from vllm_ascend.ops.triton.dcp.dcp_warmup import register_dcp_warmup

    # Draft layers are also published in the runner's static forward context.
    # Read each implementation's own config, including its draft dtype/capacity.
    seen = set()
    with worker.model_runner.jit_warmup_registry.activate():
        for layer in worker.vllm_config.compilation_config.static_forward_context.values():
            impl = getattr(layer, "impl", None)
            if not isinstance(impl, (AscendSFADCPImpl, AscendMlaDCPImpl)) or impl.dcp_size <= 1:
                continue
            mla = isinstance(impl, AscendMlaDCPImpl)
            # Physical PCP groups remain present for replicated MTP drafts,
            # even when that draft's logical PCP config is disabled.
            pcp_size = impl.pcp_group.world_size
            scatter_size = impl.dcp_size
            if pcp_size > 1:
                scatter_size = impl.tp_group.world_size if impl.dcp_size > pcp_size else 1
            config = impl.vllm_config
            scheduler = config.scheduler_config
            speculative = config.speculative_config
            query_len = 1 + (speculative.num_speculative_tokens or 0) if speculative is not None else 1
            layout = (
                config.model_config.dtype,
                impl.num_heads if mla else impl.local_num_heads,
                impl.kv_lora_rank,
                scatter_size,
                pcp_size,
                max(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * query_len),
                False if mla else not impl.enable_sparse_sfa_turboquant,
                mla,
                mla and getattr(impl, "use_a3_mla_sink", False),
            )
            if layout in seen:
                continue
            seen.add(layout)
            dtype, local_heads, head_dim, scatter_size, pcp_size, max_tokens, from_stats, mla, masked_output = layout
            register_dcp_warmup(
                dtype=dtype,
                local_heads=local_heads,
                head_dim=head_dim,
                scatter_size=scatter_size,
                pcp_size=pcp_size,
                max_tokens=max_tokens,
                from_stats=from_stats,
                mla=mla,
                masked_output=masked_output,
                # Graph padding makes these the token counts the combine sees.
                decode_buckets=getattr(config.compilation_config, "cudagraph_capture_sizes", None),
            )


def _prune_unlaunchable_registrations(registry) -> int:
    """Drop registrations whose kernels cannot compile on NPU.

    The upstream base RejectionSampler registers CUDA-only kernels during
    its own ``__init__``, which also runs on NPU inside the v1 runner's
    ``_set_up_drafter`` window; compiling those would fail
    ``registry.warmup()``.
    """
    supported_types: tuple[type, ...] = ()
    if HAS_TRITON:
        from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

        supported_types += (AscendTritonJitKernel,)

    if HAS_TILELANG:
        from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

        supported_types += (AscendTileLangJitKernel,)
    pruned = [kernel for kernel in registry._registrations if not isinstance(kernel, supported_types)]
    for kernel in pruned:
        del registry._registrations[kernel]
    return len(pruned)


def kernel_warmup(worker: NPUWorker) -> None:
    """Expand JIT warmup registrations and compile every kernel/key pair
    before ACL graph capture."""
    kernel_config = getattr(worker.vllm_config, "kernel_config", None)
    enable_jit_warmup = getattr(kernel_config, "enable_jit_warmup", True)
    if not enable_jit_warmup:
        return

    logger.info("JIT kernel warmup starting.")
    start = time.perf_counter()
    registry = worker.model_runner.jit_warmup_registry

    if HAS_TRITON:
        # Cache-dependent keys are unavailable during model construction.
        from vllm_ascend.attention.indexer import AscendSFAIndexerBackend

        with registry.activate():

            for layer in worker.vllm_config.compilation_config.static_forward_context.values():
                indexer = getattr(getattr(layer, "impl", None), "indexer", None)
                if isinstance(indexer, AscendSFAIndexerBackend):
                    indexer.register_k_cache_warmup()

        _register_dcp_warmup(worker)
    pruned = _prune_unlaunchable_registrations(registry)
    if pruned:
        logger.info("Pruned %d non-Ascend warmup registrations.", pruned)

    if len(registry) == 0:
        logger.warning(
            "JIT kernel warmup found no registered kernels; JIT kernels "
            "will compile lazily at runtime. If this run should use Ascend "
            "JIT kernels, check that the model runner held a registry "
            "window open during construction."
        )
        return

    try:
        registry.warmup()
    except Exception:
        logger.exception(
            "JIT kernel warmup failed after %.2fs.",
            time.perf_counter() - start,
        )
        raise
    logger.info("JIT kernel warmup finished in %.2fs.", time.perf_counter() - start)

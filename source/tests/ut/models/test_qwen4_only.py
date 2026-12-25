# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from vllm_ascend.models.target import validate_target


def model(arch="Qwen4MoeForConditionalGeneration", **kwargs):
    shape = dict(hidden_size=2048, num_hidden_layers=40, num_attention_heads=16,
                 num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512)
    return NS(hf_config=NS(architectures=[arch], text_config=NS(**(shape | kwargs))))


def check(main, draft=None):
    spec = None if draft is None else NS(draft_model_config=draft, target_model_config=main)
    validate_target(NS(model_config=draft or main, speculative_config=spec))


def test_target():
    check(model())


@pytest.mark.parametrize("arch", ["Qwen4ExpMTP", "DFlash2DraftModel"])
def test_auxiliary_requires_correct_target(arch):
    check(model(), model(arch))
    with pytest.raises(ValueError):
        check(model(arch))
    with pytest.raises(ValueError):
        check(model(num_experts=128), model(arch))


@pytest.mark.parametrize("wrong", [model("LlamaForCausalLM"), model(num_hidden_layers=48),
                                   model(hidden_size=4096), model(num_experts_per_tok=4)])
def test_foreign_model(wrong):
    with pytest.raises(ValueError):
        check(wrong)

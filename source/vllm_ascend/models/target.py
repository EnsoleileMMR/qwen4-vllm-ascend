# SPDX-License-Identifier: Apache-2.0
"""Only the Qwen4-35B-A3B target is supported. MTP is an internal draft."""
SHAPE = dict(hidden_size=2048, num_hidden_layers=40, num_attention_heads=16,
             num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512)
ARCHITECTURES = {"Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"}


def validate_target(config):
    model = config.model_config
    spec = config.speculative_config
    if spec is not None and model is getattr(spec, "draft_model_config", None):
        model = spec.target_model_config
    hf = model.hf_config
    text = getattr(hf, "text_config", None) or hf
    architectures = getattr(hf, "architectures", None) or []
    if not architectures or not set(architectures) <= ARCHITECTURES:
        raise ValueError(f"Only Qwen4-35B-A3B is supported, got {architectures}")
    for key, expected in SHAPE.items():
        value = getattr(text, key, None)
        if value != expected:
            raise ValueError(f"Qwen4-35B-A3B requires {key}={expected}, got {value}")

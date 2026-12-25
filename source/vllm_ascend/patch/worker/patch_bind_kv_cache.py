from typing import Any



def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Ascend KV cache layer binding for vLLM (#53781).

    Upstream ``init_kv_cache`` routes binding through ``bind_kv_cache_to_layers``,
    which calls each layer's ``bind_kv_cache`` with the standardized single-tensor
    layout (vLLM #51718). Ascend materializes per-layer ``(k, v)`` tuples and
    Mamba state lists/tuples directly. Known unpackers (including HY4 Flash
    with its one-element tuple) and opted-in layers receive these views through
    their hooks. A layer can register a ``kv_cache_adapter`` for extra setup
    without replacing its upstream hook.
    """
    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        if getattr(layer, "binds_materialized_kv_cache", False) is True:
            layer.bind_kv_cache(kv_cache)
        elif (adapter := getattr(layer, "kv_cache_adapter", None)) is not None:
            adapter(layer, kv_cache)
        else:
            layer.kv_cache = kv_cache

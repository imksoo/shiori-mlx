"""Group existing global KV reservations for unquantized Gemma 4 31B text prefill.

Only storage capacity changes.  All updates, state slices, rotary positions,
boundary captures and subsequent MTP use the original cache implementations.
"""
from pathlib import Path

DISABLE = Path(__import__("os").environ["GEMMA4_ENGINE_FLAGS"]) / 'gemma4-prefill-v2.disabled'
TARGET = "@GEMMA4_MODEL_NAME@"
FULL = tuple(range(5, 60, 6))


def group_size(scheduler, request, cache, plans, added, target):
    """Batch only otherwise-admitted native allocations, inside the same stream.

    The additional live old buffers are capped at 1 GiB. Even a large
    size-up is bounded to 1.5 GiB of destination arrays per group.
    """
    if (request is None or scheduler.config.model_name != TARGET or DISABLE.exists()
            or getattr(request, "vlm_inputs_embeds", None) is not None
            or getattr(request, "vlm_extra_keys_for_cache", None)
            or getattr(scheduler.model, "_pending_embeds", None) is not None
            or getattr(scheduler, "_pending_pressure_clear", False)
            or len(plans) != len(FULL) or len(cache) != 60 or target <= 0):
        return 1
    from mlx_vlm.models.cache import KVCache
    import mlx.core as mx

    offset = getattr(plans[0][0], "offset", None)
    if type(offset) is not int or offset <= 0:
        return 1
    peak_old = peak_new = 0
    for i, (c, capacity) in zip(FULL, plans):
        if (cache[i] is not c or type(c) is not KVCache or type(capacity) is not int
                or not capacity or capacity % 256 or c.step != 256
                or type(c.offset) is not int or c.offset != offset):
            return 1
        k,v = c.keys,c.values
        if (k.shape != v.shape or len(k.shape) != 4 or k.shape[:2] != (1,4)
                or k.shape[-1] != 512 or not offset <= k.shape[2] < capacity
                or k.dtype != mx.bfloat16 or v.dtype != k.dtype):
            return 1
        peak_old = max(peak_old,k.shape[2]*8192)
        peak_new = max(peak_new,capacity*8192)
    ceiling = min(limit for limit in (
        target, getattr(scheduler, "_memory_limit_bytes", 0),
        getattr(scheduler, "_memory_abort_limit_bytes", 0)
    ) if limit > 0)
    if ceiling - scheduler._current_usage_bytes() - added < 4*1024**3:
        return 1
    for size in (5,2):
        if size*peak_old <= 1024**3 and size*peak_new <= 1536*1024**2:
            return size
    return 1


def route(scheduler, request, cache, n, remaining, kwargs, logger):
    """Cache-only text chunks. Does not call the model or retry any forward."""
    if (scheduler.config.model_name != TARGET or DISABLE.exists()
            or getattr(request, "vlm_inputs_embeds", None) is not None
            or getattr(request, "vlm_extra_keys_for_cache", None)
            or getattr(scheduler.model, "_pending_embeds", None) is not None
            or set(kwargs) - {"next_prefill_tokens", "skip_lm_head"}
            or not (type(n) is type(remaining) is int and 0 < n <= remaining)):
        return
    lm = getattr(scheduler.model, "_language_model", None)
    if (type(lm).__module__ != "mlx_vlm.models.gemma4.language"
            or type(lm).__name__ != "LanguageModel"
            or getattr(lm.model, "first_kv_shared_layer_idx", None) != 60
            or getattr(lm.config, "num_hidden_layers", None) != 60
            or getattr(lm.config, "num_kv_shared_layers", None) != 0
            or not isinstance(cache, (tuple, list)) or len(cache) != 60):
        return
    # Preserve any adapter-owned skip_lm_head flag. The pinned official
    # adapter ignores this flag for Gemma 4 and forwards logits_to_keep.
    # The outputs of these two specific calls are discarded. MLX will often
    # also prune the original lazy projection; no full GEMM saving is assumed.
    kwargs["logits_to_keep"] = 1
    request._g4_pf_chunks = getattr(request, "_g4_pf_chunks", 0) + 1
    request._g4_pf_tokens = getattr(request, "_g4_pf_tokens", 0) + n
    if remaining == n:
        logger.info("gemma4_prefill_v2 chunks=%d tokens=%d reserved=%d last_only=1",
                    request._g4_pf_chunks, request._g4_pf_tokens, getattr(request, "_g4_pf_reserved", 0))

"""Request-local Gemma 4 assistant and verification optimisations. No global patches."""
from functools import lru_cache
from types import FunctionType, MethodType


def _bind(draft, stats):
    import mlx.core as mx
    from mlx_vlm.models.gemma4 import language
    original = language.scaled_dot_product_attention
    forward = language.Attention.__call__
    if forward.__globals__.get("scaled_dot_product_attention") is not original:
        raise TypeError("unsupported attention binding")

    def attention(queries, keys, values, cache, scale, mask, sinks=None):
        # One position with the same visible keys for every query head.
        if (not stats["fallback"] and cache is mask is sinks is None and scale == 1.
                and queries.shape == (1, 32, 1, 512)
                and isinstance(keys, mx.array) and isinstance(values, mx.array)
                and keys.shape == values.shape and keys.shape[:2] == (1, 4)
                and keys.ndim == 4 and keys.shape[-1] == 512
                and queries.dtype == keys.dtype == values.dtype == mx.bfloat16
                and 8192 <= keys.shape[2] <= 65536):
            try:
                q = queries.reshape(1, 4, 8, 512)
                out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=1.)
                stats["fast"] += 1
                return out.reshape(queries.shape)
            except (ValueError, TypeError):
                stats["fallback"] += 1
        return original(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    # Bind the existing forward to its original weights with a private lookup
    # table. The target and any other engines keep their own attention function.
    call = _local(forward, scaled_dot_product_attention=attention)
    hooks = []
    for layer in draft.model.layers:
        if layer.layer_type != 'full_attention':
            continue
        attn = layer.self_attn
        if type(attn) is not language.Attention or not isinstance(layer,dict) or layer.get('self_attn') is not attn:
            raise TypeError("unsupported assistant layout")
        hooks.append((layer, attn, MethodType(call, attn)))
    if not hooks:
        raise TypeError("no assistant attention")
    return hooks


def optimized(rounds, draft, stats):
    """Scope hooks to one single-owner generator, including close and failures."""
    try:
        original = draft.draft_block
        if 'draft_block' in vars(draft):
            raise TypeError("already wrapped")
        hooks = _bind(draft, stats)
    except (AttributeError, KeyError, TypeError, ImportError):
        stats['fallback'] += 1
        yield from rounds
        return

    def block(*args, **kw):
        width = args[3] if len(args) > 3 else kw.get('block_size')
        if type(width) is not int or width != 4 or stats['fallback']:
            return original(*args, **kw)
        try:
            for layer, _, fn in hooks:
                dict.__setitem__(layer, 'self_attn', fn)
            return original(*args, **kw)
        finally:
            for layer, attn, _ in hooks:
                dict.__setitem__(layer, 'self_attn', attn)

    object.__setattr__(draft, 'draft_block', block)
    try:
        yield from rounds
    finally:
        object.__delattr__(draft, 'draft_block')


def _local(fn, **overrides):
    local = FunctionType(fn.__code__, dict(fn.__globals__, **overrides),
                         fn.__name__, fn.__defaults__, fn.__closure__)
    local.__kwdefaults__ = fn.__kwdefaults__
    return local


def projected(rounds_fn, stats):
    """Project once per verified block, consume rows in MLX's original order.

    Adapted from the former single-request gemma4_verify_v1 implementation.
    Never pre-sample future rows. Drawing past the first rejection would shift
    the target RNG and silently change subsequent tokens.
    """
    from mlx_vlm.speculative import mtp
    if (rounds_fn is not mtp._mtp_rounds or not _supported_mtp(mtp.__file__)):
        return rounds_fn
    original = mtp._speculative_walk_deferred_greedy

    def walk(lm, target_hidden, draft_tokens, sampler, budget,
             row_id=0, base_position=None):
        if (target_hidden.ndim != 3 or target_hidden.shape[0] != 1 or
                target_hidden.shape[1] != draft_tokens.shape[1] + 1 or
                not 2 <= target_hidden.shape[1] <= 16 or
                callable(getattr(sampler, 'sample_target', None))):
            return original(lm, target_hidden, draft_tokens, sampler, budget,
                            row_id, base_position)
        with mtp.mx.stream(mtp.generation_stream):
            logits = mtp._mtp_logits_from_hidden(lm, target_hidden)
        if logits.ndim != 3 or logits.shape[:2] != target_hidden.shape[:2]:
            raise ValueError('unexpected batched projection')
        stats['projected'] += 1
        stats['rows'] += logits.shape[1]
        pos = 0

        def take_row(model, hidden):
            nonlocal pos
            if model is not lm or hidden.shape[1] != 1 or pos >= logits.shape[1]:
                raise ValueError('unexpected MTP projection order')
            pos += 1
            stats['used'] += 1
            return logits[:, pos-1:pos, :]

        sequential = _local(original, _mtp_logits_from_hidden=take_row)
        return sequential(lm, target_hidden, draft_tokens, sampler, budget,
                          row_id, base_position)

    accept = _local(mtp._mtp_acceptance_walk, _speculative_walk_deferred_greedy=walk)
    return _local(rounds_fn, _mtp_acceptance_walk=accept)


@lru_cache(maxsize=1)
def _supported_mtp(source):
    from pathlib import Path
    from hashlib import sha256
    try:
        content = Path(source).read_bytes()
    except (OSError, TypeError):
        return False
    # The adaptation relies on the exact row traversal of this MLX-VLM build.
    return sha256(content).hexdigest() == '3355818634712565de95f2074fca75a30b476c08c8342ade8858e61b75d7801f'

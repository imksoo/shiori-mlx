"""Geometry of a restored Gemma 4 31B text prefix. Never evaluate tensors."""

WINDOW = 1024


def valid_dtype(keys, values, expected):
    # Some MLX versions raise TypeError on comparisons with a missing
    # dtype. Report the precise reason even when the metadata is absent.
    a, b = getattr(keys, "dtype", None), getattr(values, "dtype", None)
    try:
        return a is not None and b is not None and a == expected and b == expected
    except (ValueError, TypeError):
        return False


def validate_layers(layers, k, *, replay=False):
    """Return a rejection reason, or None for the expected normalized layout.

    Only the private N-1 replay may reserve one unused global slot. Live
    prefill buffers have different padding and rotation rules.
    """
    if (type(k) is not int or k <= 0 or type(replay) is not bool
            or not isinstance(layers, (list, tuple)) or len(layers) != 60):
        return "length"
    # These caches are mutable. A repeated object would be advanced twice
    # by the next forward even if both positions had identical geometry.
    if len({id(layer) for layer in layers}) != 60:
        return "buffer"

    import mlx.core as mx

    local_length = min(k, WINDOW)
    global_length = k + int(replay)
    buffers = set()
    for i, layer in enumerate(layers):
        offset = getattr(layer, "offset", None)
        if type(offset) is not int or offset != k:
            return "offset"
        local = i % 6 != 5
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        shape = getattr(keys, "shape", None)
        if (not isinstance(shape, tuple) or len(shape) != 4
                or any(type(d) is not int for d in shape)
                or shape != getattr(values, "shape", None)):
            return "buffer"
        if shape[2] != (local_length if local else global_length):
            return "buffer"
        if (shape[0] != 1 or shape[1] != (16 if local else 4)
                or shape[3] != (256 if local else 512)):
            return "heads"
        if not valid_dtype(keys, values, mx.bfloat16):
            return "dtype"
        for t in (keys, values):
            if id(t) in buffers:
                return "buffer"
            buffers.add(id(t))
        if local:
            # On restoration the ring has already been placed in temporal
            # order. Its cursor is its length, not the absolute RoPE offset.
            for attr, expected in (("max_size", WINDOW), ("keep", 0), ("_idx", local_length)):
                value = getattr(layer, attr, None)
                if type(value) is not int or value != expected:
                    return "buffer"
    return None

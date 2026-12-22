"""Fail closed when extracting the 31B prefill rings for reuse.

The pinned scheduler catches exceptions per layer and rejects incomplete
extractions. Never pass an unordered pair back to its normalizer. A lost
snapshot must leave the live request and any older valid prefix intact.
"""
from .layout import WINDOW, valid_dtype


def _matches(values, expected):
    return (isinstance(values, (list, tuple)) and len(values) == len(expected)
            and all(type(b) is int and type(a) in (int, str) and str(a) == str(b)
                    for a, b in zip(values, expected)))


def _pair(state, shape, dtype):
    return (isinstance(state, (tuple, list)) and len(state) == 2
            and state[0] is not state[1]
            and state[0].shape == state[1].shape == shape
            and valid_dtype(state[0], state[1], dtype))


def normalize(layer_cache, state, meta_state, layer_idx=None):
    """Return only a chronological, dense, complete local window."""
    import mlx.core as mx

    c = layer_cache
    offset, cursor = c.offset, c._idx
    expected = (c.keep, c.max_size, offset, cursor)
    # BufferedRotatingKVCache.state returns [:cursor]. The remainder is
    # speculative rollback capacity, never part of the published snapshot.
    buffered = hasattr(c, 'start_position')
    if buffered:
        expected += (c.start_position, c.buffer_size)
    if (not _matches(meta_state, expected) or expected[:2] != (0, WINDOW)
            or offset <= 0 or not callable(getattr(c, '_temporal_order', None))):
        raise ValueError('invalid rotating snapshot metadata')
    width = state[0].shape[2]
    n = min(WINDOW, offset)
    shape = (1, 16, width, 256)
    if (type(width) is not int or not n <= width <= offset
            or not 0 < cursor <= width or not _pair(state, shape, mx.bfloat16)):
        raise ValueError('invalid rotating snapshot geometry')
    if buffered:
        if (c.start_position < 0 or c.buffer_size < 0 or cursor != width
                or c.start_position + cursor != offset):
            raise ValueError('inconsistent speculative snapshot')
    elif cursor != width and (offset <= WINDOW or width != WINDOW):
        raise ValueError('inconsistent rotating cursor')

    # Both order operations must succeed. In particular, failure on V cannot
    # silently turn a rotated K/V pair into an "already ordered" snapshot.
    ordered = tuple(c._temporal_order(t) for t in state)
    if not _pair(ordered, shape, mx.bfloat16):
        raise ValueError('incomplete temporal ordering')
    if width > n:
        ordered = tuple(mx.contiguous(t[..., -n:, :]) for t in ordered)
    if not _pair(ordered, (1, 16, n, 256), mx.bfloat16):
        raise ValueError('incomplete rotating snapshot')
    return ordered, ('0', str(WINDOW), str(offset), str(n))


def _complete(raw, states, offset):
    import mlx.core as mx

    if not states or len(states) != 60:
        return False
    buffers = set()
    for i, (layer, record) in enumerate(zip(raw, states)):
        pair = record['state']
        if layer is None:
            if pair or i % 6 != 5:
                return False
            continue
        if type(layer.offset) is not int or layer.offset != offset:
            return False
        if i % 6 == 5:
            shape = (1, 4, offset, 512)
        else:
            n = min(WINDOW, offset)
            shape = (1, 16, n, 256)
            if not _matches(record['meta_state'], (0, WINDOW, offset, n)):
                return False
        if not _pair(pair, shape, mx.bfloat16):
            return False
        for t in pair:
            if id(t) in buffers:
                return False
            buffers.add(id(t))
    return True


def install_snapshot_checks(s):
    s._normalize_rotating_snapshot_state = normalize
    extract = getattr(s, '_extract_cache_states', None)
    if extract is None:
        return

    def checked(raw_cache):
        try:
            if len(raw_cache) != 60:
                return [], None
            # The prefill hook intentionally replaces *all* global layers
            # with None. A partial set can never be a valid boundary.
            live = [c for c in raw_cache if c is not None]
            if len(live) not in (50, 60) or len({id(c) for c in live}) != len(live):
                return [], None
            offset = raw_cache[0].offset
            states, config = extract(raw_cache)
            if _complete(raw_cache, states, offset):
                return states, config
        except (IndexError, KeyError, TypeError, ValueError, AttributeError, RuntimeError):
            pass
        return [], None

    s._extract_cache_states = checked
    s._gemma4_strict_snapshots = True

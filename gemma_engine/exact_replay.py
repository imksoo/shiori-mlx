"""Per-model RAM fragments for replaying the identical Gemma text input.

The paged store owns immutable N (tool) or N-4 (normal assistant header)
prefixes. Reassemble N-1 on a private request only. Never publish the
reassembled table, modify a shared block, or persist the fragments.
"""
from array import array
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from hashlib import blake2b
from secrets import token_bytes

from .guard import _MODEL, _plain
from .layout import WINDOW, validate_layers

LIMIT = 32 * 1024**2


def endpoint(q):
    if not _plain(q):
        return 0
    n = len(q.prompt_token_ids)
    if n > 1 and getattr(q, '_stable_tool', False):
        return n
    if n > 4 and q.generation_prompt_start == n-4 and not getattr(q, 'generation_prompt_persists', False):
        return n-4
    return 0


@dataclass(frozen=True)
class Fragment:
    base: int
    # Tuples of detached bfloat16 bytes and geometry, never serialized.
    pieces: tuple
    size: int
    ring: int = 0


class Store:
    def __init__(self):
        self.entries = OrderedDict()
        self.salt = token_bytes(32)
        self.used = 0
        self.checks = {}
        self.reset()

    def reset(self):
        self.stats = dict(kv_exact_saved=0, kv_exact_hit=0, kv_exact_miss=0,
                          kv_exact_error=0, kv_exact_base=0, kv_exact_tool=0,
                          kv_handoff_isolation_failed=0, kv_handoff_discarded=0)

    def key(self, ids):
        return blake2b(array('I', ids), key=self.salt, digest_size=32).digest()

    def checksum(self, key, item):
        h = blake2b(key=key, digest_size=16)
        h.update(array("I", [item.base, item.ring]))
        for shape, raw in item.pieces:
            h.update(array("I", shape))
            h.update(raw)
        return h.digest()

    def get(self, key):
        item = self.entries.get(key)
        if item is not None and self.checks.get(key) != self.checksum(key, item):
            self.stats['kv_exact_error'] = 1
            return None
        return item

    def put(self, key, item):
        if item.size > LIMIT:
            return
        old = self.entries.pop(key, None)
        if old is not None:
            self.used -= old.size
        self.checks[key] = self.checksum(key, item)
        self.entries[key] = item
        self.used += item.size
        while self.used > LIMIT or len(self.entries) > 32:
            stale, removed = self.entries.popitem(last=False)
            self.checks.pop(stale)
            self.used -= removed.size
        self.stats['kv_exact_saved'] = 1

    def snapshot(self):
        return dict(self.stats, kv_exact_ram_bytes=self.used)

    def clear(self):
        self.entries.clear()
        self.checks.clear()
        self.used = 0


def _valid(layer, local, pos, mx):
    k, v = layer.keys, layer.values
    layout = type(layer).__module__, type(layer).__name__
    known = (layout[0] in ('mlx_vlm.models.cache', 'mlx_lm.models.cache')
             and layout[1] == ('RotatingKVCache' if local else 'KVCache'))
    if local and layout[1] == 'PrefillReadyRotatingKVCache':
        known = layout[0] in ('omlx.cache._rotating_subclass', 'omlx.models.vlm')
    return (known
            and type(layer.offset) is int and layer.offset == pos
            and k.dtype == v.dtype == mx.bfloat16
            and k.shape == v.shape and len(k.shape) == 4 and k.shape[:2] == (1, 16 if local else 4)
            and k.shape[3] == (256 if local else 512)
            and k.shape[2] >= (min(pos, WINDOW) if local else pos)
            and (not local or (layer.max_size == WINDOW and layer.keep == 0
                and type(layer._idx) is int and 0 <= layer._idx <= k.shape[2]
                and (pos >= WINDOW or layer._idx == pos))))


def capture(mx, layers, n, base):
    import numpy as np
    if len(layers) != 60 or base not in (n, n-4):
        raise ValueError('unexpected prefill layout')
    pieces = []
    ring = None
    for i, c in enumerate(layers):
        local = i % 6 != 5
        if not _valid(c, local, n-1, mx):
            raise ValueError('unexpected prefill positions')
        if local:
            idx = c._idx if c.keys.shape[2] == WINDOW and n > WINDOW else 0
            if ring is not None and ring != idx:
                raise ValueError('inconsistent window')
            ring = idx
        if base == n and (not local or n <= WINDOW):
            continue
        for v in (c.keys, c.values):
            if local:
                x = c._temporal_order(v)
                x = x[:, :, -WINDOW:-WINDOW+1, :] if base == n else x[:, :, -3:, :]
            else:
                x = v[:, :, base:n-1, :]
            pieces.append(mx.contiguous(x))
    if pieces:
        mx.eval(*pieces)
    data = tuple((tuple(x.shape), np.asarray(x.view(mx.uint16)).tobytes()) for x in pieces)
    return Fragment(base, data, sum(len(raw) for _, raw in data), ring or 0)


def rebuild(mx, layers, n, item):
    import numpy as np
    base = item.base
    if len(layers) != 60 or base not in (n, n-4):
        raise ValueError('invalid fragment')
    pieces = iter(item.pieces)
    out = []
    for i, original in enumerate(layers):
        c = copy(original)
        local = i % 6 != 5
        if not _valid(c, local, base, mx):
            raise ValueError('invalid base')
        if local and (c._idx != min(base, WINDOW) or c.keys.shape[2] != c._idx):
            raise ValueError('unnormalized ring')
        for name in ('keys', 'values'):
            if not local and base == n:
                # There is already a free slot for the final token. KVCache
                # reads through offset only and overwrites this slot.
                continue
            x = getattr(c, name)[:, :, :base, :]
            if base == n and (not local or n <= WINDOW):
                y = x[:, :, :-1, :]
            else:
                shape, raw = next(pieces)
                if shape != (1, x.shape[1], 1 if base == n else 3, x.shape[3]):
                    raise ValueError('invalid piece')
                z = mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
                if base == n:
                    y = mx.concatenate([z, x[:, :, :-1, :]], axis=2)
                else:
                    y = mx.concatenate([x, z], axis=2)
                    if local:
                        y = y[:, :, -WINDOW:, :]
                    else:
                        pad = mx.zeros((1, 4, 1, 512), dtype=x.dtype)
                        y = mx.concatenate([y, pad], axis=2)
            setattr(c, name, mx.contiguous(y))
        c.offset = n-1
        if local:
            c._idx = min(n-1, WINDOW)
        out.append(c)
    if next(pieces, None) is not None:
        raise ValueError('extra piece')
    mx.eval(*[v for c in out for v in (c.keys, c.values)])
    return out


def install(s):
    import mlx.core as mx
    from threading import local
    if (s.config.model_name != _MODEL or s.config.max_num_seqs != 1
            or s.config.paged_cache_block_size != WINDOW
            or not getattr(s, '_gemma4_input_guard', None)):
        raise RuntimeError('unexpected exact replay backend')
    cache = s.block_aware_cache
    memo = Store()
    pending = local()
    prepare = s._prepare_prefix_cache_for_request
    fetch = cache.fetch_cache
    restore = cache.reconstruct_cache
    route = s._route_to_vlm_mtp
    guard = s._guard_prefill_chunk

    def checked_width(n_tokens, *, request_id=None, **kw):
        size = guard(n_tokens, request_id=request_id, **kw)
        if size != n_tokens:
            q = s.requests.get(request_id)
            if q is not None:
                # A shortened forward has not followed the stable schedule.
                q.skip_cache_store = True
        return size

    def prepare_request(q):
        if q.request_id in s._prefix_cache_prepared or not endpoint(q):
            return prepare(q)
        q._exact_applied = False
        pending.request = q
        pending.table = pending.fragment = None
        try:
            value = prepare(q)
            # The guard has checked all offsets, buffers and remaining IDs.
            # Release the physical prefix without ever writing a synthetic
            # N-1 block or passing modified lengths to the store worker.
            if getattr(q, '_exact_applied', False):
                if (q.cached_tokens == len(q.prompt_token_ids)-1
                        and q.block_table is pending.table and q.block_table is not None):
                    cache.release_cache(q.request_id)
                    q.block_table = None
                    q._exact_ring = pending.fragment.ring
                else:
                    q._exact_applied = False
                    memo.stats['kv_exact_error'] = 1
            return value
        finally:
            pending.request = pending.table = pending.fragment = None

    def lookup(request_id, tokens, *args, **kw):
        q = getattr(pending, 'request', None)
        if q is None or q.request_id != request_id or q.prompt_token_ids is not tokens:
            return fetch(request_id, tokens, *args, **kw)
        key = memo.key(tokens)
        frag = memo.get(key)
        if frag and frag.base == endpoint(q):
            memo.entries.move_to_end(key)
            table, suffix = fetch(request_id, tokens, *args, **kw)
            if table is not None and table.num_tokens == frag.base:
                pending.table, pending.fragment = table, frag
            else:
                memo.stats['kv_exact_miss'] = 1
            return table, suffix
        if getattr(q, '_stable_tool', False):
            # The full N ring alone cannot be rewound. Search only up to
            # N-1 but retain every original token after the real prefix.
            table, _ = fetch(request_id, tokens[:-1], *args, **kw)
            return table, tokens[table.num_tokens if table else 0:]
        return fetch(request_id, tokens, *args, **kw)

    def restore_request(table, *args, **kw):
        original = restore(table, *args, **kw)
        if not original or table is not getattr(pending, 'table', None):
            return original
        q, frag = pending.request, pending.fragment
        if (table.request_id != q.request_id or not table.block_ids
                or table.num_tokens != frag.base or endpoint(q) != frag.base
                or s._bypass_hot_cache_under_pressure()):
            memo.stats['kv_exact_miss'] = 1
            return original
        n = len(q.prompt_token_ids)
        try:
            if validate_layers(original, frag.base) is not None or not all(
                    _valid(c, i % 6 != 5, frag.base, mx) for i, c in enumerate(original)):
                raise ValueError('invalid physical prefix')
            with mx.stream(s._stream):
                revised = rebuild(mx, original, n, frag)
            if validate_layers(revised, n-1, replay=True) is not None:
                raise ValueError('invalid private replay')
        except Exception:
            memo.stats['kv_exact_error'] = 1
            q.skip_cache_store = True
            return None
        # Only this request's logical length changes. Do not mutate the
        # shared physical block counts, keys, hash chain or parent links.
        table.num_tokens = n-1
        q.skip_cache_store = True
        q._exact_applied = True
        memo.stats.update(kv_exact_base=frag.base, kv_exact_tool=int(n == frag.base))
        return revised

    def kickoff(request, prefilled_cache, last_tokens, *args, **kw):
        n = len(request.prompt_token_ids)
        # Both pinned prefill implementations leave one token pending.
        # BatchGenerator seeds its history with the other N-1 IDs.
        if (not n or last_tokens != request.prompt_token_ids[-1:]
                or len(prefilled_cache) != 60
                or any(c.offset != n-1 for c in prefilled_cache)):
            request.skip_cache_store = True
            raise RuntimeError('Gemma prefill handoff mismatch')
        if request.requeued_output_tokens or request.requeue_row_state is not None:
            # BatchGenerator resumes the saved sampler/stop matcher and
            # subtracts already-emitted tokens from the generation limit.
            return None
        base = endpoint(request)
        proposed = None
        if base and not request.skip_cache_store and not s._bypass_hot_cache_under_pressure():
            try:
                with mx.stream(s._stream):
                    proposed = capture(mx, prefilled_cache, n, base)
            except Exception:
                memo.stats['kv_exact_error'] = 1
        # The pinned MTP route can decline *after* some or all layers have
        # consumed the last token. BatchGenerator will consume it again on
        # fallback. Always keep the original N-1 cache for that path, not
        # just for exact replays. New MLX handles permit copy-on-write.
        replay = (getattr(request, '_exact_applied', False) and base
                  and request.cached_tokens == n-1)
        try:
            layers = [copy(c) for c in prefilled_cache]
            with mx.stream(s._stream):
                for i, c in enumerate(layers):
                    if c is prefilled_cache[i]:
                        raise ValueError('shared layer')
                    for name in ('keys', 'values'):
                        v = getattr(c, name)
                        if v is None and c.offset == 0:
                            continue
                        # Restore the physical ordering as well as the logical
                        # positions for a singleton immediately after a wrap.
                        idx = request._exact_ring if replay else 0
                        if i % 6 != 5 and 0 < idx < WINDOW:
                            v = mx.concatenate([v[:, :, -idx:, :], v[:, :, :-idx, :]], axis=2)
                            c._idx = idx
                        else:
                            v = mx.array(v)
                        if v is getattr(prefilled_cache[i], name):
                            raise ValueError('shared tensor handle')
                        setattr(c, name, v)
        except Exception:
            # No model call has run. The original remains safe for fallback.
            request.skip_cache_store = True
            memo.stats['kv_handoff_isolation_failed'] += 1
            return None
        uid = route(request, layers, last_tokens, *args, **kw)
        if uid is None and any(c.offset != n-1 for c in layers):
            request.skip_cache_store = True
            memo.stats['kv_handoff_discarded'] += 1
        if uid is not None and replay:
            memo.stats['kv_exact_hit'] = 1
        if uid is not None and proposed is not None:
            state = s._vlm_mtp_active.get(uid)
            if (state is not None and state.request is request
                    and len(state.prompt_cache) == 60
                    and all(c.offset == n for c in state.prompt_cache)):
                memo.put(memo.key(request.prompt_token_ids), proposed)
        return uid

    s._guard_prefill_chunk = checked_width
    s._prepare_prefix_cache_for_request = prepare_request
    cache.fetch_cache = lookup
    cache.reconstruct_cache = restore_request
    s._route_to_vlm_mtp = kickoff
    return memo

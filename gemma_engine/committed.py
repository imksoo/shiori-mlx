"""One-publisher KV transactions for the pinned, single-row Gemma 4 backend.

A mutable list is the request's publication handle. The caller cannot observe
the proposed cursors while a forward, a rejection replay, or a shared-KV
rebuild runs. Storage beyond the end of a committed prefix is scratch; the
pinned global caches only append there. Never clone the long global history.
"""
from collections import Counter
from functools import wraps

_counts = Counter(normal_commits=0, normal_aborts=0, mtp_commits=0, mtp_aborts=0,
                  mtp_rejected_tokens=0, mtp_rejected_rounds=0, mtp_verified=0,
                  mtp_retained=0, packed_checks=0, packed_mismatch=0)
_installed = None


def stats():
    return dict(_counts)


def _require(ok, reason):
    if not ok:
        _counts['error_' + reason] += 1
        raise RuntimeError('Gemma KV transaction: ' + reason)


def _ordered(items, expected):
    return len(items) == len(expected) and all(a is b for a, b in zip(items, expected))


def _fork(c, mx, local, batch, width, packed_type):
    # The pinned cache implementations use plain instance dictionaries.
    # Clone the descriptors and keep the 31B layer ownership token unchanged.
    cls = type(c)
    if cls is packed_type:
        _require(not local and not batch and '_commit_bits' not in vars(c), 'packed_slot')
    else:
        valid = (('BatchRotatingKVCache',) if local else ('BatchKVCache',)) if batch else (
            ('RotatingKVCache', 'PrefillReadyRotatingKVCache', 'BufferedRotatingKVCache')
            if local else ('KVCache',))
        _require(cls.__name__ in valid and cls.__module__ in (
            'mlx_vlm.models.cache', 'mlx_lm.models.cache',
            'omlx.models.vlm', 'omlx.cache._rotating_subclass'), 'cache_type')
    _require('update_and_fetch' not in vars(c), 'pending_write')
    new = object.__new__(cls)
    new.__dict__ = vars(c).copy()
    if local:
        _require(c.max_size == 1024 and getattr(c, 'keep', 0) == 0, 'window')
        if cls.__name__ == 'BufferedRotatingKVCache':
            _require(c.start_position + c._idx == c.offset and
                     c._idx >= min(c.offset, c.max_size), 'window_start')
        elif width == 1:
            # A one-token native ring can overwrite the oldest *valid*
            # element; use independent MLX handles. A multi-token ring update
            # concatenates instead. A buffered ring appends or reallocates.
            if c.keys is not None:
                new.keys, new.values = mx.array(c.keys), mx.array(c.values)
                _require(new.keys is not c.keys and new.values is not c.values,
                         'ring_isolation')
    if batch:
        # Some cache implementations use in-place operations on padding.
        for name in ('offset', 'left_padding', '_lengths', '_right_padding'):
            value = getattr(c, name, None)
            if value is not None:
                setattr(new, name, mx.array(value))
                _require(getattr(new, name) is not value, 'batch_isolation')
    return new


class _NativeWrite:
    """One proposal append to a private, natively trimmable local buffer."""
    __slots__ = ('target', 'start', 'width', 'used')

    def __init__(self, c, start, width):
        self.target, self.start, self.width, self.used = c, start, width, False

    def __call__(self, keys, values):
        c = self.target
        _require(not self.used and c.is_speculating and c.offset == self.start
                 and keys.shape[2] == values.shape[2] == self.width, 'native_write')
        self.used = True
        return type(c).update_and_fetch(c, keys, values)


class _Work:
    __slots__ = ('mx', 'parent', 'before', 'start', 'width', 'layers',
                 'slots', 'batch', 'packed', 'packed_type', 'native')

    def __init__(self, mx, parent, width, packed_type, *, speculative):
        _require(type(parent) is list and len(parent) == 60 and
                 len(set(map(id, parent))) == 60, 'parent')
        _require(type(width) is int and width >= 1, 'width')
        self.mx, self.parent, self.before = mx, parent, tuple(parent)
        self.width = width
        self.packed_type = packed_type
        self.batch = type(parent[0].offset) is not int
        if self.batch:
            _require(not speculative and all(c.offset.shape == (1,) for c in parent), 'batch')
            base = mx.concatenate([c.offset for c in parent]).tolist()
            _require(len(set(base)) == 1, 'batch_base')
            self.start = base[0]
        else:
            self.start = parent[0].offset
            _require(self.start >= 0 and all(type(c.offset) is int and c.offset == self.start
                                             for c in parent), 'base')
        self.layers = [_fork(c, mx, i % 6 != 5, self.batch, width, packed_type)
                       for i, c in enumerate(parent)]
        self.slots = tuple(self.layers)
        self.packed = tuple(c for c in self.slots if type(c) is packed_type)
        _require(not self.packed or (speculative and len(self.packed) == 9 and
                                    type(self.slots[59]) is not packed_type), 'packed_count')
        self.native = ()
        if speculative:
            # oMLX installs start_speculation dynamically when external MTP
            # starts. That path records no _rotating.updates in mlx-vlm.
            self.native = tuple(_NativeWrite(c, self.start, width)
                                for i,c in enumerate(self.slots)
                                if i % 6 != 5 and callable(getattr(c, 'start_speculation', None)))
            for write in self.native:
                write.target.update_and_fetch = write

    def detach(self):
        # Do this even if the model raises before returning a transaction.
        for write in self.native:
            c = write.target
            if vars(c).get('update_and_fetch') is write:
                del c.update_and_fetch

    def verify(self, result):
        # No host/GPU synchronization before the ordinary acceptance walk.
        _require(_ordered(self.layers, self.slots) and
                 all(type(c.offset) is int and c.offset == self.start + self.width
                     for c in self.slots), 'verify_end')
        tx = result.rollback_state
        _require(tx.active and tx.length == self.width and
                 _ordered(tx.caches, self.slots), 'native_transaction')
        _require(len(tx._entries) == len(self.native) and
                 len(tx._rotating) + len(self.native) == 50, 'transaction_coverage')
        for (c, start), write in zip(tx._entries, self.native):
            _require(write.target is c and write.used and start == self.start
                     and c.is_speculating and c.update_and_fetch is write, 'native_update')
        for i, c in enumerate(self.slots):
            if i % 6 == 5:
                _require(tx.cache_advance(c) == self.width, 'global_update')
            elif not getattr(c, 'is_speculating', False):
                record = tx._rotating.get(id(c))
                _require(record is not None and record.cache is c and len(record.updates) == 1
                         and all(t.shape[2] == self.width for t in record.updates[0]), 'local_update')

    def publish(self, retained):
        mx, pos = self.mx, self.start + retained
        _require(_ordered(self.layers, self.slots), 'work_order')
        arrays = []
        checks = []
        for c in self.slots:
            if type(c) is self.packed_type:
                checks.append(c._commit_bits)
                del c._commit_bits
                arrays.append(c.data)
            else:
                arrays.extend((c.keys, c.values))
            if not self.batch:
                _require(type(c.offset) is int and c.offset == pos, 'commit_end')
            if hasattr(c, 'start_position'):
                _require(c.start_position + c._idx == pos and c._idx >= min(1024, pos),
                         'commit_window')
            _require('update_and_fetch' not in vars(c) and not getattr(c,'is_speculating',False),
                     'pending_replay')
        if self.batch:
            offsets = mx.concatenate([c.offset for c in self.slots])
            arrays.append(offsets)
        if checks:
            exact = mx.all(mx.stack(checks))
            arrays.append(exact)
        # Reject lazy failures, including a failed local rejection replay,
        # before any layer or token is visible to the serving loop.
        mx.eval(arrays)
        if checks:
            _counts['packed_checks'] += len(checks)
            if not exact.item():
                _counts['packed_mismatch'] += 1
                _require(False, 'packed_append')
        if self.batch:
            _require(offsets.tolist() == [pos] * 60, 'batch_end')
        else:
            _require(all(c.offset == self.start for c in self.before), 'parent_moved')
        _require(_ordered(self.parent, self.before), 'parent_order')
        # No callbacks or evaluation in this publication. One scheduler thread
        # owns a request and there is no yield until this slice has completed.
        self.parent[:] = self.slots


class _Round:
    """Keep the pinned verifier's sampling and rollback exactly as-is."""
    __slots__ = ('result', 'model', 'work')

    def __init__(self, result, model, work):
        self.result, self.model, self.work = result, model, work

    def __getattr__(self, name):
        return getattr(self.result, name)

    def abort(self):
        if self.work is not None:
            self.work = None
            _counts['mtp_aborts'] += 1
            self.result.abort()

    def commit(self, model, caches, accepted, block_size):
        work = self.work
        _require(work is not None, 'inactive')
        try:
            _require(model is self.model and caches is work.parent and
                     type(accepted) is int and 0 <= accepted < work.width and
                     block_size == work.width, 'acceptance')
            self.result.commit(model, work.layers, accepted, block_size)
            _require(not self.result.rollback_state.active, 'uncommitted')
            work.publish(accepted + 1)
        except BaseException:
            self.abort()
            raise
        self.work = None
        rejected = work.width - accepted - 1
        _counts['mtp_commits'] += 1
        _counts['mtp_verified'] += work.width
        _counts['mtp_retained'] += accepted + 1
        _counts['mtp_rejected_tokens'] += rejected
        _counts['mtp_rejected_rounds'] += int(rejected > 0)


def _wrap_verify(mx, original, packed_type):
    @wraps(original)
    def verify(lm, verify_input, prompt_cache, *args, **kwargs):
        result = None
        try:
            _require(verify_input.shape[0] == 1 and 2 <= verify_input.shape[1] <= 16, 'verify_input')
            work = _Work(mx, prompt_cache, verify_input.shape[1], packed_type, speculative=True)
            try:
                result = original(lm, verify_input, work.layers, *args, **kwargs)
                work.verify(result)
            finally:
                work.detach()
            return _Round(result, lm, work)
        except BaseException:
            _counts['mtp_aborts'] += 1
            if result is not None:
                result.abort()
            raise
    return verify


def _wrap_normal(mx, original, packed_type):
    @wraps(original)
    def normal(self, inputs=None, inputs_embeds=None, mask=None, cache=None, *args, **kwargs):
        if cache is None or len(self.model.layers) != 60:
            return original(self, inputs, inputs_embeds, mask, cache, *args, **kwargs)
        try:
            # This pinned model verifies via speculative_verify_hidden; a
            # second legacy transaction nested in a regular call is unsupported.
            _require(not kwargs.get('speculative_verify'), 'legacy_verify')
            x = inputs if inputs is not None else inputs_embeds
            _require(x.shape[0] == 1, 'row_count')
            work = _Work(mx, cache, x.shape[1], packed_type, speculative=False)
            out = original(self, inputs, inputs_embeds, mask, work.layers, *args, **kwargs)
            work.publish(work.width)
        except BaseException:
            _counts['normal_aborts'] += 1
            raise
        _counts['normal_commits'] += 1
        return out
    return normal


def _wrap_packed(mx, original, fixed):
    @wraps(original)
    def append(self, k, v):
        _require('_commit_bits' not in vars(self), 'duplicate_pack')
        out = original(self, k, v)
        # Check only the omitted coordinates of the incoming rows using
        # the initial compression's bit criterion. Evaluate nine flags once.
        self._commit_bits = mx.array_equal(fixed(k).view(mx.uint16),
                                          (fixed(v) * self.w).view(mx.uint16))
        return out
    return append


def _carry(source, destination):
    for name in ('_owned_kv_lane', '_owned_kv_generation'):
        label = getattr(source, name, None)
        if label is not None:
            setattr(destination, name, label)


def _conversions(packed_type):
    initialize = packed_type.__init__
    expand = packed_type.dense

    @wraps(initialize)
    def compress(self, c, a, stats):
        initialize(self, c, a, stats)
        _carry(c, self)

    @wraps(expand)
    def dense(self):
        out = expand(self)
        _carry(self, out)
        return out

    return compress, dense


def install():
    global _installed
    import mlx.core as mx
    from mlx_vlm.models.gemma4 import language
    from mlx_vlm.speculative import mtp
    from omlx.speculative import gemma4_kv640_v2 as pack, gemma4_verify_v1 as routes
    if _installed is not None:
        _require(_installed == (language.LanguageModel.__call__, mtp._mtp_verify_target,
                                pack._Packed.update_and_fetch, pack._Packed.__init__,
                                pack._Packed.dense), 'replaced')
        return
    calls = (_wrap_normal(mx, language.LanguageModel.__call__, pack._Packed),
             _wrap_verify(mx, mtp._mtp_verify_target, pack._Packed),
             _wrap_packed(mx, pack._Packed.update_and_fetch, pack.fixed),
             *_conversions(pack._Packed))
    (language.LanguageModel.__call__, mtp._mtp_verify_target, pack._Packed.update_and_fetch,
     pack._Packed.__init__, pack._Packed.dense) = calls
    # Projected verification copies function globals when the route is built.
    routes._routes.cache_clear()
    _installed = calls

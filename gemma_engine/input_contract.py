"""Trace the one accepted prefill of a single text-only Gemma request.

The pinned adapter forwards _omlx_prefill, final MTP, and the ordinary batch
decoder through __call__. Only input IDs and offsets are inspected. No attention
arrays or generated IDs are evaluated for diagnostics or retained after end().
"""
from functools import wraps


def _aligned(cache, position, batch=False):
    if not isinstance(cache, (list, tuple)) or len(cache) != 60:
        return False
    if len({id(c) for c in cache}) != 60:
        return False
    offsets = [getattr(c, 'offset', None) for c in cache]
    if all(type(x) is int for x in offsets):
        return all(x == position for x in offsets)
    if not batch or any(getattr(x, 'shape', None) != (1,) for x in offsets):
        return False
    # BatchGenerator merges scalar caches and represents positions as vectors.
    # Check absolute offset, not the sliding window's saturated _offset.
    import mlx.core as mx
    return mx.concatenate(offsets).tolist() == [position] * 60


class _Input:
    def __init__(self, expected):
        self.expected = self.ids = tuple(expected)
        self.request = self.serial = None
        self.phase = 'pending'
        self.base = self.cursor = self.calls = self.attempts = 0
        self.error = self.fallback = self.mtp = 0
        self.cache_id = None

    def require(self, condition, code):
        if not condition or self.error:
            if not self.error:
                self.error = code
            if self.request is not None:
                self.request.skip_cache_store = True
            raise RuntimeError('Gemma input verification failed')

    def prepare(self, q):
        self.require(self.request is None or self.request is q, 1)
        self.request = q
        ids = tuple(q.prompt_token_ids)
        extra = q.requeued_output_tokens
        self.require(self.expected and type(extra) is int and extra >= 0
                     and len(ids) == len(self.expected) + extra
                     and ids[:len(self.expected)] == self.expected
                     and (not extra or ids[len(self.expected):] == tuple(q.output_token_ids)), 1)
        k = q.cached_tokens
        self.require(type(k) is int and 0 <= k < len(ids), 2)
        serial = tuple(getattr(q, name, 0) for name in (
            '_kv_retry_serial', 'prefill_oom_retries', 'cache_corruption_retries',
            'generation_overflow_retries', 'memory_requeues', 'packed_prefill_excluded'))
        if self.phase == 'pending' or serial != self.serial:
            # A fresh attempt after an exception must start cold. A paused
            # prefill instead continues this attempt at its observed cursor.
            self.require(not self.attempts or k == 0, 2)
            self.serial = serial
            self.attempts += 1
            self.ids = ids
            self.base = self.cursor = k
            self.calls = self.mtp = self.fallback = 0
            self.cache_id = id(q.prompt_cache) if k else None
            self.phase = 'prefill'
        self.require(self.phase == 'prefill' and ids == self.ids and k == self.cursor
                     and (not k or self.cache_id == id(q.prompt_cache)), 2)
        self.require(not k or _aligned(q.prompt_cache, k), 3)

    def forward(self, call, model, input_ids, cache, args, kwargs):
        self.require(self.phase in ('prefill', 'trial', 'batch'), 4)
        lo, n = self.cursor, len(self.ids)
        batch = self.phase == 'batch'
        self.require(len(input_ids.shape) == 2 and input_ids.shape[0] == 1, 4)
        hi = lo + input_ids.shape[1]
        if self.phase == 'prefill' and n == 1 and not self.base:
            # A single cold token can go straight to BatchGenerator.
            batch = True
        if self.phase == 'prefill' and not batch:
            self.require(lo < hi < n, 4)
            if self.cache_id is None:
                self.cache_id = id(cache)
            self.require(self.cache_id == id(cache), 4)
        else:
            self.require(lo == n - 1 and hi == n, 4)
        self.require(tuple(input_ids[0].tolist()) == self.ids[lo:hi], 5)
        self.require(_aligned(cache, lo, batch), 6)
        value = call(model, input_ids, *args, cache=cache, **kwargs)
        self.require(_aligned(cache, hi, batch), 7)
        if self.phase == 'trial':
            # A successful forward can still be rejected during mx.eval,
            # sampling or generator setup. Wait for the scheduler's decision.
            self.phase = 'provisional'
        else:
            self.cursor = hi
            self.calls += 1
            if batch:
                self.phase = 'done'
        return value

    def route(self, original, scheduler, q, cache, last, args, kwargs):
        n = len(self.ids)
        self.require(q is self.request and self.phase == 'prefill'
                     and self.cursor == n-1 and tuple(last) == self.ids[-1:]
                     and (self.cache_id is None or id(cache) == self.cache_id)
                     and _aligned(cache, n-1), 8)
        self.phase = 'trial'
        uid = original(q, cache, last, *args, **kwargs)
        if uid is None:
            # Only exact_replay's unmodified original may be retried.
            self.require(self.phase in ('trial', 'provisional') and _aligned(cache, n-1), 9)
            self.phase = 'batch'
            self.fallback = 1
        else:
            active = scheduler._vlm_mtp_active.get(uid)
            self.require(self.phase == 'provisional' and active is not None
                         and active.request is q and _aligned(active.prompt_cache, n), 10)
            self.cursor = n
            self.calls += 1
            self.phase = 'done'
            self.mtp = 1
        return uid

    def snapshot(self):
        return dict(input_verified=int(self.phase == 'done' and self.cursor == len(self.ids)
                                       and self.error == 0 and self.calls > 0),
                    input_expected=len(self.ids), input_restored=self.base,
                    input_forwarded=self.cursor-self.base, input_forward_calls=self.calls,
                    input_attempts=self.attempts, input_mtp=self.mtp,
                    input_batch_fallback=self.fallback, input_check_error=self.error)


class InputContract:
    def __init__(self):
        self._active = None

    def begin(self, expected_ids):
        if self._active is not None or not expected_ids:
            raise RuntimeError('Invalid Gemma admission state')
        self._active = _Input(expected_ids)

    def snapshot(self):
        active = self._active
        if active is None:
            return dict(input_verified=0)
        return active.snapshot()

    def end(self):
        self._active = None

    def install(self, scheduler):
        model = scheduler.model
        base = type(model)
        if getattr(base, '_engine_input_contract', False) or scheduler.config.max_num_seqs != 1:
            raise RuntimeError('Unexpected Gemma adapter configuration')
        call = base.__call__
        prepare = scheduler._prepare_prefix_cache_for_request
        route = scheduler._route_to_vlm_mtp

        @wraps(call)
        def checked(model, input_ids, cache=None, *args, **kwargs):
            active = self._active
            if active is None or active.phase == 'done':
                return call(model, input_ids, *args, cache=cache, **kwargs)
            return active.forward(call, model, input_ids, cache, args, kwargs)

        # Special methods are resolved on the class. Instrument *this adapter*
        # only, preserving inherited methods and signature introspection. Do
        # not patch the shared class or hold this model alive across unloads.
        monitored = type(base.__name__, (base,), dict(
            __module__=base.__module__, __slots__=(), __call__=checked,
            _engine_input_contract=True))
        object.__setattr__(model, '__class__', monitored)

        def on_prepare(request):
            active = self._active
            result = prepare(request)
            if active is not None:
                active.prepare(request)
            return result

        def on_route(request, cache, last, *args, **kwargs):
            active = self._active
            if active is None:
                return route(request, cache, last, *args, **kwargs)
            return active.route(route, scheduler, request, cache, last, args, kwargs)

        scheduler._prepare_prefix_cache_for_request = on_prepare
        scheduler._route_to_vlm_mtp = on_route

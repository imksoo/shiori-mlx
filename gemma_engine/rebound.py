"""Carry named producer ownership across private 31B restore and replay.

Set up after exact_replay.install on an idle dedicated scheduler. The ledger
only spans one synchronous read, on the calling thread. A superseded local
checkpoint is not held, and each global chain is released at concatenation.
"""
from collections import Counter
from dataclasses import dataclass
from threading import local
from types import MappingProxyType

from . import owned, exact_replay as replay
from .layout import WINDOW

_FULL = tuple(range(5,60,6))
_LOCAL = tuple(i for i in range(60) if i%6 != 5)
_ROLES = ('keys','values')
_live = local()
_stats = Counter()
_hooks = None


def stats():
    return dict(_stats)


class _Reject(ValueError):
    pass


def _need(ok, reason):
    if not ok:
        _stats['error_' + reason] += 1
        raise _Reject('KV role binding: ' + reason)


def _inputs(layers):
    """Check ownership before taking even the first array reference."""
    owners = owned.owners()
    _need(len(layers)==len(owners)==60, 'count')
    family = getattr(layers[0], '_owned_kv_generation', None)
    _need(family is not None and all(
        getattr(c, '_owned_kv_lane', None) is owners[i]
        and getattr(c, '_owned_kv_generation', None) is family
        for i,c in enumerate(layers)), 'owner')
    pairs = tuple((c.keys,c.values) for c in layers)
    _need(len({id(t) for pair in pairs for t in pair})==120, 'alias')
    return pairs


def _bind(layers, expected):
    owners = owned.owners()
    _need(len(layers)==len(expected)==len(owners)==60, 'count')
    _need(all(c.keys is expected[i][0] and c.values is expected[i][1]
              for i,c in enumerate(layers)), 'pair')
    _need(len({id(t) for pair in expected for t in pair})==120, 'alias')
    ticket = owned._Label()
    for i,c in enumerate(layers):
        c._owned_kv_lane = owners[i]
        c._owned_kv_generation = ticket


class _Transit(list):
    # This container lives only between restore and VLM conversion. Its
    # destination is a fresh plain list with no GPU references to the source.
    __slots__ = ('expected',)

    def __init__(self, rows, expected):
        super().__init__(rows)
        self.expected = tuple(expected)
        self.inspect()

    def inspect(self):
        actual = _inputs(self)
        _need(len(self.expected)==60 and all(a is b for pair,ref in zip(actual,self.expected)
                for a,b in zip(pair,ref)), 'transit')
        return self.expected


class _Ledger:
    def __init__(self):
        self.parts = {i: [] for i in _FULL}
        self.tip = self.seen = self.combined = 0
        self.expected = [None]*60
        self.rebuilt = None

    def take(self, arrays, rows):
        # Seal the descriptor at the endpoint verified by the storage stage.
        _need(len(rows)==60, 'rows')
        pairs = tuple((arrays[f'layer_{i}_state_0'], arrays[f'layer_{i}_state_1'])
                      for i in range(60))
        _need(all(rows[i][j] is p[j] for i,p in enumerate(pairs)
                  for j in (0,1)), 'read')
        self.seen += 1
        for i in _FULL:
            self.parts[i].append(pairs[i])
        if all(pairs[i][0].shape != (1,) for i in _LOCAL):
            self.tip = self.seen
            for i in _LOCAL:
                self.expected[i] = pairs[i]

    def combine(self, mx, rows):
        _need(self.combined < 10 and 0 < self.tip == len(rows), 'tip')
        i = _FULL[self.combined]
        series = self.parts.pop(i)[:self.tip]
        _need(all(r.get('keys') is series[j][0] and r.get('values') is series[j][1]
                  for j,r in enumerate(rows)), 'order')
        # Concatenate the named arrays already owned here. Never derive
        # a new truth by enumerating a caller-supplied list of layer pairs.
        k = mx.concatenate([pair[0] for pair in series],axis=2)
        v = mx.concatenate([pair[1] for pair in series],axis=2)
        self.expected[i] = (k,v)
        self.combined += 1
        return dict(keys=k,values=v,offset=k.shape[2],cache_type='KVCache')

    def finish(self, layers):
        _need(self.combined==10 and self.tip and not self.parts, 'incomplete')
        _bind(layers, self.expected)
        self.expected.clear()
        _stats['restored'] += 1


@dataclass(frozen=True)
class _Bound(replay.Fragment):
    roles: object = None


def _fields(n,base):
    _need(base == n or base == n-4, 'base')
    owners = owned.owners()
    for i, owner in enumerate(owners):
        if base == n and (n <= WINDOW or i%6==5):
            continue
        for role in _ROLES:
            yield i, (owner, role)


def _capture(mx, layers, n, base):
    import numpy as np
    parents = _inputs(layers)
    ring = None
    for i,c in enumerate(layers):
        _need(replay._valid(c,i%6!=5,n-1,mx), 'geometry')
        if i%6 != 5:
            width = c.keys.shape[2]
            _need(width<=WINDOW or c._idx==width, 'cursor')
            idx = c._idx if width==WINDOW and n>WINDOW else 0
            _need(ring is None or ring==idx, 'ring')
            ring = idx
    clipped = {}
    for i,key in _fields(n,base):
        t = parents[i][0 if key[1]=='keys' else 1]
        if i%6 != 5:
            t = layers[i]._temporal_order(t)
            t = t[:,:,-WINDOW:-WINDOW+1,:] if base==n else t[:,:,-3:,:]
        else:
            t = t[:,:,base:n-1,:]
        clipped[key] = mx.contiguous(t)
    if clipped:
        mx.eval(*clipped.values())
    named = {key:(tuple(t.shape),np.asarray(t.view(mx.uint16)).tobytes())
             for key,t in clipped.items()}
    pieces = tuple(named.values())
    _stats['fragment_saved'] += 1
    return _Bound(base, pieces, sum(len(raw) for _,raw in pieces),
                  ring or 0, MappingProxyType(named))


def _ordered(item,n):
    _need(type(item) is _Bound and type(item.roles) is MappingProxyType,'origin')
    fields = tuple(key for _,key in _fields(n,item.base))
    _need(len(fields)==len(item.roles)==len(item.pieces) and
          all(item.roles.get(k) is item.pieces[p] for p,k in enumerate(fields)),
          'fragment')
    # Store's checksum covers item.pieces. Bind its immutable members by
    # role again immediately before passing them to the fixed ring builder.
    return replay.Fragment(item.base,tuple(item.roles[key] for key in fields),
                           item.size,item.ring)


def _install_handlers(mx):
    global _hooks
    from omlx.cache.type_handlers import KVCacheHandler
    if _hooks is not None:
        _need((KVCacheHandler.concatenate_states,replay.capture,replay.rebuild)==_hooks,'hook')
        return
    concatenate = KVCacheHandler.concatenate_states
    assemble = replay.rebuild

    def combine(self, states):
        ledger = getattr(_live,'ledger',None)
        if ledger is None:
            return concatenate(self,states)
        return ledger.combine(mx,states)

    def rebuild(mx, layers, n, item):
        ledger = _live.ledger
        ledger.finish(layers)
        result = assemble(mx,layers,n,_ordered(item,n))
        ledger.rebuilt = _inputs(result)
        _stats['fragment_restored'] += 1
        return result

    _hooks = (combine,_capture,rebuild)
    KVCacheHandler.concatenate_states,replay.capture,replay.rebuild = _hooks


def install(scheduler):
    import mlx.core as mx
    cache, tier = scheduler.block_aware_cache, scheduler.paged_ssd_cache_manager
    _need(len(owned.owners())==60 and hasattr(tier,'_kv_sealed'),'model')
    _install_handlers(mx)
    decode = tier._reconstruct_cache_data
    restore = cache.reconstruct_cache
    adapter = scheduler.model
    convert = adapter.restore_cache

    def named(arrays,*args,**kwargs):
        rows = decode(arrays,*args,**kwargs)
        ledger = getattr(_live,'ledger',None)
        if ledger is not None and rows is not None:
            ledger.take(arrays,rows)
        return rows

    def reconstruct(*args,**kwargs):
        _need(not hasattr(_live,'ledger'),'nested')
        _live.ledger = ledger = _Ledger()
        try:
            rows = restore(*args,**kwargs)
            if rows is None:
                return None
            if ledger.rebuilt is None:
                ledger.finish(rows)
                return _Transit(rows,_inputs(rows))
            return _Transit(rows,ledger.rebuilt)
        except _Reject:
            return None
        finally:
            del _live.ledger

    def transfer(rows):
        # Both normal and replay caches have already been associated with a
        # role before VLM conversion. The fixed adapter preserves exact handles.
        try:
            _need(type(rows) is _Transit,'transit')
            original = rows.inspect()
            result = convert(rows)
            _need(type(result) is list,'adapter')
            _bind(result,original)
            _stats['transferred'] += 1
            return result
        except _Reject:
            # Admission guard sees missing layers and restarts with zero KV.
            return []

    tier._reconstruct_cache_data = named
    cache.reconstruct_cache = reconstruct
    object.__setattr__(adapter, 'restore_cache', transfer)

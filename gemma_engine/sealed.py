"""One immutable set of named, CPU-owned KV buffers for RAM and the SSD writer.

The only mutable attribute of a published record is its durability flag.
Neither the queued generation ticket nor the model's layer tags own arrays.
No pinned library or module-level loader is modified.
"""
from collections import Counter, OrderedDict
from collections.abc import Mapping
from threading import local
from types import FunctionType, MappingProxyType

from .chain import LAYOUT, LOCAL

_FIELDS = tuple(f'layer_{i}_state_{side}' for i in range(60) for side in (0,1))
_NAMES = frozenset(_FIELDS)
_LOCAL = frozenset(LOCAL)


def _require(ok):
    if not ok:
        raise ValueError('invalid dedicated KV publication')


class _Row(dict):
    """Carry slot ownership across prefill snapshots and boundary merge."""
    __slots__ = ('owner', 'batch', 'family', 'pair', '_global', '_staging')

    def __init__(self, data, owner, batch, full, staging, family=None):
        super().__init__(data)
        self.owner, self.batch, self.family = owner, batch, family
        self._global, self._staging = full, staging and not full
        self.pair = tuple(data['state'])
        super().__setitem__('state',self.pair)

    def __setitem__(self,key,value):
        if key=='state':
            if self._global and not value:
                # The local window snapshot deliberately omits global K/V.
                self.pair = ()
            elif len(value)!=len(self.pair) or any(a is not b for a,b in zip(value,self.pair)):
                # The vendor stages local windows by replacing both handles
                # with contiguous views. Derive these only from our own pair.
                # Discard the caller's lazy views before they are evaluated.
                _require(self._staging and len(value)==len(self.pair)==2)
                from mlx import core as mx
                self.pair = tuple(mx.contiguous(t) for t in self.pair)
                self._staging = False
            value=self.pair
        super().__setitem__(key,value)


def _coherent(rows, owners):
    if len(rows) != 60:
        return False
    for i, row in enumerate(rows):
        if (type(row) is not _Row or row.owner is not owners[i] or row.get('state') is not row.pair
                or row.batch is not rows[5 if i%6==5 else 0].batch):
            return False
    return _same_source(rows[0],rows[5])


def _same_source(left, right):
    # Native batch conversions can legitimately omit the label. When
    # present it must identify the same immutable source on both sides.
    return left.family is None or right.family is None or left.family is right.family


class _Block(tuple):
    """All slot addresses fixed before entering the generic serializer."""
    __slots__ = ()

    def __new__(cls, pairs):
        _require(len(pairs)==60 and all(isinstance(p,(list,tuple)) and len(p)==2 for p in pairs))
        block = super().__new__(cls, (tuple(p) for p in pairs))
        _require(len({id(t) for pair in block for t in pair})==120)
        return block


class _Encoding:
    __slots__ = ('key','block','raw')

    def __init__(self,key,block):
        self.key, self.block = key, block
        self.raw = {}

    def encode(self, array, extract):
        i = len(self.raw)
        _require(i < 120 and array is self.block[i//2][i%2])
        buf, dtype, shape = extract(array)
        _require(type(buf) is bytes)
        item = buf, dtype, tuple(shape)
        self.raw[_FIELDS[i]] = item
        return item

    def release(self, key, raw):
        _require(self.key == key and len(self.raw)==120 and len(raw)==120
                 and all(raw.get(k) is item for k,item in self.raw.items()))
        frozen = MappingProxyType(self.raw)
        self.raw = {}
        return frozen


def _freeze(raw):
    _require(raw.keys()==_NAMES)
    fixed = {}
    for name in _FIELDS:
        buf,dtype,shape = raw[name]
        _require(type(buf) is bytes and type(dtype) is str)
        fixed[name] = buf,dtype,tuple(shape)
    return MappingProxyType(fixed)


class _Record(Mapping):
    """Legacy consumers can mark a version clean but cannot alter its data."""
    __slots__ = ('_storage','_dirty')

    def __init__(self,key,entry,previous):
        meta = entry['block_metadata']
        raw = entry['tensors_raw']
        h = entry['file_metadata']
        _require(meta.block_hash==key and h.get('block_hash')==key.hex()
                 and tuple(entry['layer_cache_types'])==LAYOUT
                 and '_kv_generation' in entry and 'arrays' not in entry)
        if previous is not None:
            # Chain.reduce replaces an interior checkpoint by sharing its
            # global tensors and dropping the local ones. No in-place edits.
            old = previous['tensors_raw']
            _require(previous['_kv_generation'] is not entry['_kv_generation'])
            for name in _FIELDS:
                b,d,s = raw[name]
                if name in _LOCAL:
                    _require((b,d,tuple(s))==(bytes(4),'F32',(1,)))
                else:
                    _require(b is old[name][0] and (d,tuple(s))==old[name][1:])
        if type(raw) is not MappingProxyType:
            raw = _freeze(raw)
        _require(raw.keys()==_NAMES)
        self._storage = MappingProxyType(dict(entry,tensors_raw=raw,
                                        file_metadata=MappingProxyType(dict(h)),
                                        layer_cache_types=LAYOUT))
        self._dirty = entry.get('dirty',True)

    def __getitem__(self,k):
        return self._dirty if k=='dirty' else self._storage[k]

    def __len__(self):
        return len(self._storage)

    def __iter__(self):
        return iter(self._storage)

    def __setitem__(self,key,value):
        if key!='dirty' or value is not False:
            raise TypeError('read-only KV record')
        self._dirty = False


class _Hot(OrderedDict):
    def __setitem__(self,key,entry):
        super().__setitem__(key,_Record(key,entry,self.get(key)))


def _serializer(manager, counts):
    # Resolve the hook only for this manager. A module-global override would
    # also intercept unrelated disk reads or asynchronous save jobs.
    vendor = manager.save_block.__func__
    extract = vendor.__globals__['_extract_tensor_bytes']
    state = local()
    put = manager._hot_cache_put

    def encode(array):
        return state.work.encode(array,extract)

    def bind(block_hash,entry):
        work = getattr(state,'work',None)
        if work is not None:
            raw = work.release(block_hash,entry['tensors_raw'])
            entry = dict(entry,tensors_raw=raw)
            counts['blocks'] += 1
        elif entry.get('dirty',True):
            # The only other dirty source is a pending write read back to RAM.
            _require(type(entry['tensors_raw']) is MappingProxyType)
        return put(block_hash,entry)

    private = FunctionType(vendor.__code__,dict(vendor.__globals__,_extract_tensor_bytes=encode),
                           vendor.__name__,vendor.__defaults__,vendor.__closure__)
    private.__kwdefaults__ = vendor.__kwdefaults__

    def save(block_hash, cache_data, *args, **kwargs):
        try:
            # Superseded tip stripping and backfill can supply a fresh list
            # assembled from previously restored data. Rebind those rows here.
            if type(cache_data) is not _Block:
                cache_data = _Block(cache_data)
                counts['rewrite'] += 1
            _require(not hasattr(state,'work'))
        except (TypeError,ValueError,IndexError):
            counts['rejected'] += 1
            return False
        state.work = _Encoding(block_hash,cache_data)
        try:
            return private(manager,block_hash,cache_data,*args,**kwargs)
        finally:
            del state.work

    manager.save_block = save
    manager._hot_cache_put = bind


def install_sealed(scheduler):
    """After integrity and version gates and before pressure / elastic hooks."""
    from .owned import owners
    m = scheduler.paged_ssd_cache_manager
    cache = scheduler.block_aware_cache
    lanes = owners()
    if (len(lanes)!=60 or len(set(lanes))!=60 or not hasattr(m,'_kv_claimed')
            or m._hot_cache or m is not cache.paged_ssd_cache):
        raise RuntimeError('KV publication must start on an empty dedicated manager')
    counts = m._kv_sealed = Counter()
    m._hot_cache = _Hot()
    _serializer(m,counts)
    decode = m._reconstruct_cache_data
    capture = scheduler._extract_cache_states
    slices = cache._extract_block_tensor_slice

    def unpack(arrays,file_metadata,num_layers,layer_cache_types=None):
        # Existing integrity attestation expects a dict. Only copy the header.
        if type(file_metadata) is MappingProxyType:
            file_metadata = dict(file_metadata)
        result = decode(arrays,file_metadata,num_layers,layer_cache_types)
        if result is not None:
            if len(result)!=60 or any(arrays.get(n) is not result[i//2][i%2]
                                       for i,n in enumerate(_FIELDS)):
                counts['rejected'] += 1
                return None
            counts['decoded'] += 1
        return result

    def take(raw_cache):
        families = {getattr(c, '_owned_kv_generation',None) for c in raw_cache}
        families.discard(None)
        if len(families)>1 or len(raw_cache)!=60 or any(getattr(c,'_owned_kv_lane',lanes[i]) is not lanes[i]
                                     for i,c in enumerate(raw_cache)):
            counts['rejected'] += 1
            return [],None
        rows,config = capture(raw_cache)
        if not rows:
            return rows,config
        batch = object()
        staging = raw_cache[5] is None
        family = next(iter(families), None)
        return [_Row(r,lanes[i],batch,i%6==5,staging,family) for i,r in enumerate(rows)],config

    def split(cache_data, start_idx, end_idx, model_cache_config=None,
              is_last_block=False, snapshot_cache_data=None,
              externalize_arrays=False, live_state_at_true_end=False):
        if (not _coherent(cache_data,lanes) or
                (snapshot_cache_data is not None and
                    (not _coherent(snapshot_cache_data,lanes)
                     or not _same_source(cache_data[5],snapshot_cache_data[0])))):
            counts['rejected'] += 1
            return None
        data = slices(cache_data,start_idx,end_idx,model_cache_config,is_last_block,
                      snapshot_cache_data,externalize_arrays,live_state_at_true_end)
        if not data:
            return data
        try:
            return _Block(data)
        except (TypeError,ValueError,IndexError):
            counts['rejected'] += 1
            return None

    m._reconstruct_cache_data = unpack
    scheduler._extract_cache_states = take
    cache._extract_block_tensor_slice = split
    return counts

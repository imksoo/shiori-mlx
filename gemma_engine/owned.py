"""Per-forward private KV destinations for the pinned 60-layer Gemma 4 VLM.

Installed in this candidate process before model construction. There are no
changes to the shared MLX runtime on disk. The raw layer table never selects
where a computed attention pair is written.
"""
from collections import Counter
from pathlib import Path
from threading import local
from types import FunctionType
import json

_state = local()
_counts = Counter()
_installed = None
_owners = ()
_PREFIX = 'language_model.model.layers.'


def owners():
    # Only the opaque labels survive model unload. No reference to MLX data.
    return _owners


class _Label:
    __slots__ = ()

    def __deepcopy__(self, memo):
        return self


def stats():
    return dict(_counts)


def require(test, reason):
    if not test:
        _counts['error_' + reason] += 1
        raise RuntimeError('owned KV: ' + reason)


def _unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), 'duplicate_name')
    return data


def _parts(i):
    for side in ('q', 'k', 'v', 'o'):
        if side == 'v' and i % 6 == 5:
            continue
        for field in ('weight', 'scales', 'biases'):
            yield side + '_proj', field
    for side in ('k', 'q'):
        yield side + '_norm', 'weight'


def _key(i, role, field):
    return f'{_PREFIX}{i}.self_attn.{role}.{field}'


class Source:
    """Take the actual handles at the named shard reader, before dict merge."""
    def __init__(self, path):
        self.root = Path(path).resolve()
        index = (self.root / 'model.safetensors.index.json').read_bytes()
        wm = json.loads(index, object_pairs_hook=_unique)['weight_map']
        self.files = {}
        for i in range(60):
            for role, field in _parts(i):
                key = _key(i, role, field)
                self.files.setdefault(wm[key], set()).add(key)
        self.weights = {}

    def take(self, filename, tensors):
        path = Path(filename)
        if path.parent.resolve() != self.root:
            return
        names = self.files.get(path.name, set())
        found = {k for k in tensors if k.startswith(_PREFIX) and '.self_attn.' in k}
        require(names == found, 'shard')
        for k in names:
            require(k not in self.weights, 'duplicate_source')
            self.weights[k] = tensors[k]

    def assemble(self, pairs):
        data = _unique(pairs)
        require(len(self.weights) == 810 and len({id(x) for x in self.weights.values()}) == 810,
                'missing_source')
        for k, value in self.weights.items():
            require(data.get(k) is value, 'weight_exchange')
            # This is the handle from the named source, never a positional update.
            data[k] = value
        return list(data.items())


class Lane:
    """Capture projection roles only once, directly after named weight loading."""
    __slots__ = ('index', 'owner', 'decoder', 'attn', 'shape', 'project', 'rotate',
                 'norm', 'out', 'guard', 'scale')

    def __init__(self, i, decoder, weights):
        attn = decoder.self_attn
        full = i % 6 == 5
        self.index = i
        self.owner = _Label()
        self.decoder = decoder
        self.attn = attn
        self.shape = (4, 512) if full else (16, 256)
        require(decoder.layer_idx == attn.layer_idx == i and attn.n_heads == 32
                and (attn.n_kv_heads, attn.head_dim) == self.shape
                and bool(attn.use_k_eq_v) == full and bool(attn.is_sliding) != full,
                'layer_config')
        self.guard = tuple((getattr(attn, role), field, weights[_key(i,role,field)])
                           for role,field in _parts(i))
        self.project = attn.q_proj, attn.k_proj, None if full else attn.v_proj
        self.rotate = attn.rope
        self.norm = attn.q_norm, attn.k_norm, attn.v_norm
        self.out = attn.o_proj
        self.scale = attn.scale
        self.verify()

    def verify(self):
        for module, field, expected in self.guard:
            require(module[field] is expected, 'projection')

    def destination(self, c):
        tag = getattr(c, '_owned_kv_lane', None)
        require(tag is None or tag is self.owner, 'slot')
        if tag is None:
            c._owned_kv_lane = self.owner
        # Bind the destination here. Attention may only present the hidden state.
        write = c.update_and_fetch
        packed = type(c).__name__ == '_Packed'
        q_proj, k_proj, v_proj = self.project
        q_norm, k_norm, v_norm = self.norm
        rotate = self.rotate
        shape = self.shape
        def produce(mx, x):
            b, n, _ = x.shape
            q = q_norm(q_proj(x).reshape(b,n,32,shape[1]))
            raw = k_proj(x).reshape(b,n,*shape)
            value_input = raw if v_proj is None else v_proj(x).reshape(b,n,*shape)
            offset = mx.array(c.offset)
            k = rotate(k_norm(raw).transpose(0,2,1,3), offset=offset)
            v = v_norm(value_input).transpose(0,2,1,3)
            if packed:
                keys, values = write(k=k, v=v)
            else:
                keys, values = write(keys=k, values=v)
            q = rotate(q.transpose(0,2,1,3), offset=offset)
            return q, keys, values, offset
        return produce


class Frame:
    """Stack-local, single-use destinations, independent of mutable caller lists."""
    def __init__(self, text, caches):
        self.plan = text._owned_kv_plan
        self.slots = tuple(caches)
        require(len(self.slots) == len(text.layers) == 60 and
                len(set(map(id, self.slots))) == 60, 'unique')
        require(tuple(text.previous_kvs) == tuple(range(60)), 'shared')
        generations = {getattr(c, '_owned_kv_generation', None) for c in self.slots}
        generations.discard(None)
        require(len(generations) <= 1, 'mixed_history')
        # A family denotes a committed history, not an attempt counter.
        # A speculative rollback may restore the original rotating __dict__.
        self.family = next(iter(generations)) if generations else _Label()
        self.position = 0
        for i, lane in enumerate(self.plan):
            require(text.layers[i] is lane.decoder and lane.decoder.self_attn is lane.attn,
                    'layer_order')
            lane.verify()
        self.dest = tuple(lane.destination(self.slots[lane.index]) for lane in self.plan)

    def take(self, attention, cache):
        i = self.position
        require(i < 60 and self.plan[i].attn is attention and self.slots[i] is cache,
                'destination')
        self.position += 1
        return self.plan[i], self.dest[i]


def install(path):
    global _installed
    if _installed is not None:
        require(_installed == Path(path).resolve(), 'checkpoint')
        return
    from mlx_vlm import utils
    from mlx_vlm.models.gemma4 import gemma4, language
    from mlx_vlm.models.cache import BufferedRotatingKVCache
    source = Source(path)
    shard = utils._load_safetensors
    loader = gemma4.Model.load_weights
    make = language.LanguageModel.make_cache
    core = language.Gemma4TextModel.__call__
    original = language.Attention.__call__

    buffer = BufferedRotatingKVCache.from_cache.__func__

    def buffered(cls, other, *args, **kwargs):
        c = buffer(cls, other, *args, **kwargs)
        for name in ('_owned_kv_lane', '_owned_kv_generation'):
            tag = getattr(other, name, None)
            if tag is not None:
                setattr(c, name, tag)
        return c

    def read(filename):
        tensors = shard(filename)
        source.take(filename, tensors)
        return tensors

    def load(self, pairs, *args, **kwargs):
        global _owners
        text = self.language_model.model
        if len(text.layers) != 60:
            return loader(self, pairs, *args, **kwargs)
        try:
            result = loader(self, source.assemble(pairs), *args, **kwargs)
            plan = tuple(Lane(i, layer, source.weights) for i,layer in enumerate(text.layers))
            object.__setattr__(text, '_owned_kv_plan', plan)
            _owners = tuple(lane.owner for lane in plan)
            _counts['source_weights'] += len(source.weights)
            return result
        finally:
            source.weights.clear()

    def make_cache(self):
        caches = make(self)
        if len(self.model.layers) == 60:
            require(len(caches) == 60, 'new_cache')
            generation = _Label()
            for lane in self.model._owned_kv_plan:
                caches[lane.index]._owned_kv_generation = generation
                caches[lane.index]._owned_kv_lane = lane.owner
        return caches

    def forward(self, *args, **kwargs):
        cache = kwargs.get('cache', args[3] if len(args) > 3 else None)
        if len(self.layers) != 60 or cache is None:
            return core(self, *args, **kwargs)
        require(getattr(_state, 'frame', None) is None, 'nested')
        frame = _state.frame = Frame(self, cache)
        try:
            result = core(self, *args, **kwargs)
            require(frame.position == 60 and len(cache) == 60 and
                    all(c is cache[i] for i,c in enumerate(frame.slots)), 'incomplete')
            for slot in frame.slots:
                slot._owned_kv_generation = frame.family
            _counts['forwards'] += 1
            _counts['writes'] += 60
            return result
        finally:
            _state.frame = None

    state, check = _state, require
    def attention(self, x, mask=None, cache=None, shared_kv=None, offset=None):
        frame = getattr(state, 'frame', None)
        if frame is None:
            check(cache is None or self.config.num_hidden_layers != 60, 'unbound')
            return original(self, x, mask, cache, shared_kv, offset)
        check(shared_kv is None, 'foreign_kv')
        lane, produce = frame.take(self, cache)
        q, keys, values, offset = produce(mx, x)
        output = scaled_dot_product_attention(q, keys, values, cache=cache,
                                              scale=lane.scale, mask=mask)
        output = output.transpose(0,2,1,3).reshape(x.shape[0],x.shape[1],-1)
        return lane.out(output), (keys, values), offset

    # Metal dispatch installs its SDPA implementation into the language
    # module for a single synchronous forward. Resolve SDPA there at call time.
    language.Attention.__call__ = FunctionType(attention.__code__, vars(language),
                                               '__call__', attention.__defaults__,
                                               attention.__closure__)
    BufferedRotatingKVCache.from_cache = classmethod(buffered)
    utils._load_safetensors = read
    gemma4.Model.load_weights = load
    language.LanguageModel.make_cache = make_cache
    language.Gemma4TextModel.__call__ = forward
    _installed = source.root

"""Request-local Gemma 4 31B K=V packing for short MTP verify forwards.

Layout of arXiv:2611.23035. Storage is local to one decode. The assistant
owns the last dense full layer. The scheduler only sees stock KV for export.
"""
import hashlib
from functools import lru_cache
from pathlib import Path
import mlx.core as mx
from mlx_vlm.models.gemma4 import language
from mlx_vlm.models import cache as mc
from omlx.speculative.gemma4_verify_v1 import clone
from . import gemma4_kernel640_v2 as kernel

DISABLE = Path(__import__("os").environ["GEMMA4_ENGINE_FLAGS"]) / 'gemma4-kv640-v2.disabled'
FULL = tuple(range(5,59,6))
MAX = 131072

def fixed(x):
    return mx.concatenate((x[...,64:256],x[...,320:]),axis=-1)

def rot(x):
    return mx.concatenate((x[...,:64],x[...,256:320]),axis=-1)

def undo(x):
    return mx.concatenate((x[...,384:448],x[...,:192],x[...,448:],x[...,192:384]),axis=-1)

def pack(k,v):
    return mx.concatenate((rot(k),fixed(v),rot(v)),axis=-1)

def unpack(data,w):
    return (undo(mx.concatenate((data[...,128:512]*w,data[...,:128]),axis=-1)),
            undo(data[...,128:]))

@lru_cache(maxsize=1)
def supported():
    from mlx_vlm.speculative import cache_state
    known=((language,'11b18be652f570529bb5fd7e6df7f788456cc8b77a0943fdd4a5591dfc254106'),
           (mc,'a94f2c37a5e268b5ade0e925a2951a0476141f10d3fc2f59940514c2f7b0ec0f'),
           (cache_state,'f42beb9025e913cc56d0419e178330097a96896d4866c999699d02af5d1dd923'))
    return all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==s for m,s in known)

@lru_cache(maxsize=1)
def ready():
    if not supported() or not mx.metal.is_available():return False
    try:
        if kernel.kernel_max_rows(8,mx.bfloat16)<2:return False
        # No sampler calls or changes to the request RNG. Sentinels beyond the valid length.
        q=mx.zeros((1,32,4,512),mx.bfloat16)
        v=mx.concatenate((mx.ones((1,4,61,640),mx.bfloat16),mx.zeros((1,4,3,640),mx.bfloat16)),axis=2)
        for width in (2,3,4):
            y=kernel.fused_verify_sdpa(q[:,:,:width],v,v,61,1.)
            if not mx.all(y==1).item():return False
        return True
    except Exception:
        return False

class _Packed:
    def __init__(self,c,a,stats):
        k,v=c.state
        self.stats=stats
        self.offset=c.offset
        self.w=mx.contiguous(fixed(a.k_norm.weight).astype(mx.bfloat16))
        self.data=mx.contiguous(pack(k,v))
        # Never compress an incompatible/approximate prefix.
        check=fixed(k).view(mx.uint16)
        if not mx.array_equal(check,(self.data[...,128:512]*self.w).view(mx.uint16)).item():
            raise ValueError('Unrepresentable prefix')
        mx.eval(self.data,self.w)

    def make_mask(self,*a,**kw):
        return mc.create_attention_mask(*a,offset=self.offset,**kw)
    def size(self):return self.offset
    def trim(self,n):
        if n<0:raise ValueError('Negative trim')
        n=min(n,self.offset)
        self.offset-=n
        return n
    def is_trimmable(self):return True
    @property
    def nbytes(self):return self.data.nbytes
    @property
    def state(self):return unpack(self.data[...,:self.offset,:],self.w)
    def update_and_fetch(self,k,v):
        n=k.shape[2]
        if k.shape!=(1,4,n,512) or v.shape!=k.shape or k.dtype!=mx.bfloat16 or v.dtype!=k.dtype:
            raise ValueError('Unexpected Gemma4 KV append')
        end=self.offset+n
        if end>self.data.shape[2]:
            add=((end-self.data.shape[2]+511)//512)*512
            self.data=mx.concatenate((self.data,mx.zeros((1,4,add,640),mx.bfloat16)),axis=2)
        self.data[...,self.offset:end,:]=pack(k,v)
        self.offset=end
        # Lazily reconstruct only if an ordinary SDPA call requires it.
        return self.state
    def dense(self):
        cache=mc.KVCache()
        cache.state=tuple(mx.contiguous(x) for x in self.state)
        mx.eval(cache.keys,cache.values)
        return cache

def _dense(cache):
    restored=list(cache)
    for i in FULL:
        if type(cache[i]) is not _Packed:raise ValueError('Partial pack')
        restored[i]=cache[i].dense()
    return restored

EXPORT_DISABLE = Path(__import__("os").environ["GEMMA4_ENGINE_FLAGS"]) / 'gemma4-kv640-export.disabled'

def _export_views(request, cache, stats, end):
    """Make a bounded storage view only. Never rewind a live generator.

    Gemma commits the bonus and accepted drafts before the scheduler sees a
    stop. Only subtract a proven tail within the last short verify round.
    No token contents, ordinary ring-cache rewinds, or requeued sequences.
    """
    from copy import copy
    obs=getattr(request,'_g4_observe_v2',None)
    target=stats.base+request.num_output_tokens
    extra=end-target
    if (not 1<=extra<=3 or len(cache)!=60 or stats.retired or not stats.active
            or stats.calls!=9*stats.rounds or not stats.rounds
            or not (stats.base<=stats.last_begin<target<end<=stats.last_begin+stats.last_width)
            or not 2<=stats.last_width<=4
            or request.num_prompt_tokens!=stats.base or request.num_output_tokens<2
            or request.get_finish_reason()!='stop' or request.sampling_params.stop
            or request.requeued_output_tokens or request.memory_requeues
            or getattr(request,'specprefill_indices',None) is not None
            or not obs or not obs.done or obs.invalid or not obs.mtp or obs.route!='project'
            or obs.counts['rounds']+obs.counts['accepted']!=end-stats.base
            or any(c.offset!=end for c in cache) or EXPORT_DISABLE.exists()):
        return None
    views=[]
    for i,c in enumerate(cache):
        if i in FULL:
            if (type(c) is not _Packed or c.stats is not stats or c.data.shape[2]<end):
                return None
        elif i==59:
            if (type(c) is not mc.KVCache or c.keys.shape[2]<end or c.values.shape[2]<end):
                return None
        else:
            if (type(c) is not mc.BufferedRotatingKVCache or c.keep or c.max_size<=0
                    or c.start_position<0 or c.start_position+c._idx!=end
                    or c._idx-extra<min(c.max_size,target)
                    or c.keys.shape[2]<c._idx or c.values.shape[2]<c._idx):
                return None
        view=copy(c)
        if (view is c or view.trim(extra)!=extra or view.offset!=target
                or c.offset!=end):
            return None
        views.append(view)
    return views

def for_storage(request,cache,logger):
    """Called inside the cache extraction try block, after the final emit."""
    s=request._g4_kv640_v2
    if not s.active:return cache
    if getattr(request,'skip_cache_store',False):return None
    end=cache[-1].offset
    target=s.base+request.num_output_tokens
    if end>target:
        try:
            views=_export_views(request,cache,s,end)
            if views:
                # Nine materialized BF16 K/V pairs, plus workspace and headroom.
                import psutil
                if psutil.virtual_memory().available < (len(FULL)+2)*target*8192+4*1024**3:
                    views=None
            if views:
                out=_dense(views)
                if all(c.offset==target for c in out) and all(c.offset==end for c in cache):
                    logger.info('gemma4_kv640_v2 export_trim=%d layers=60',end-target)
                    logger.info('gemma4_kv640_v2 store=dense layers=9')
                    return out
        except Exception:
            logger.warning('gemma4_kv640_v2 export_check_failed')
        s.log(logger,'skip')
        return None
    if not (s.base<=end<=target and
            all(c.offset==end for c in cache)):
        s.log(logger,'skip')
        return None
    out=_dense(cache)
    logger.info('gemma4_kv640_v2 store=dense layers=9')
    return out

class Stats:
    def __init__(self,base):
        self.base=base
        self.last_begin=self.last_width=0
        self.rounds=self.calls=0
        self.active=self.retired=False
    def log(self,logger,event):
        logger.info('gemma4_kv640_v2 event=%s calls=%d rounds=%d',event,self.calls,self.rounds)

def _eligible(cache,layers):
    if (len(cache)!=60 or len(layers)!=60 or type(cache[59]) is not mc.KVCache
            or getattr(language.Attention,'_omlx_verify_attn_patched',False)
            or getattr(language.Attention.__call__,'__globals__',None) is not vars(language)):
        return False
    n=cache[-1].offset
    if (type(n) is not int or not 8192<=n<=65536 or any(c.offset!=n for c in cache)):
        return False
    for i in FULL:
        c,a=cache[i],layers[i].self_attn
        if (type(c) is not mc.KVCache or type(a) is not language.Attention or
            not a.use_k_eq_v or a.is_sliding or a.rope.rope_angles!=64 or a.rope.traditional
            or a.k_norm.weight.shape!=(512,) or a.scale!=1.0
            or a.n_heads!=32 or a.n_kv_heads!=4 or a.head_dim!=512
            or getattr(c,'left_padding',None) is not None or getattr(c,'right_padding',None) is not None):
            return False
        if any(x.dtype!=mx.bfloat16 or x.shape!=(1,4,n,512) for x in c.state):return False
    return True

def _dispatch(original, on_retire=None):
    def attention(queries,keys,values,cache,scale,mask,sinks=None):
        if type(cache) is _Packed and not cache.stats.retired:
            l=queries.shape[2]
            reason='attention_guard'
            if (scale==1. and sinks is None and type(mask) is str and mask=='causal'
                    and 2<=l<=4 and queries.shape==(1,32,l,512) and queries.dtype==mx.bfloat16
                    and 32<=cache.offset<=cache.data.shape[2]<=MAX+512):
                try:
                    q=mx.concatenate((rot(queries),fixed(queries)*cache.w),axis=-1)
                    y=kernel.fused_verify_sdpa(q,cache.data,cache.data,cache.offset,scale)
                    cache.stats.calls+=1
                    return undo(y)
                except (TypeError,RuntimeError,ValueError):
                    reason='attention_exception'
            # Same forward, same append. No second model call or RNG replay.
            cache.stats.retired=True
            if on_retire is not None:
                on_retire(reason,l)
        return original(queries,keys,values,cache=cache,scale=scale,mask=mask,sinks=sinks)
    return attention

def select(decode,target,drafter,cache,request,budget,logger):
    if (not isinstance(cache,list) or len(cache)!=60 or type(budget) is not int
            or budget<128 or type(cache[59]) is not mc.KVCache
            or not 8192<=cache[59].offset<=65536 or DISABLE.exists()):
        return decode,cache
    lm=target._language_model
    if (type(lm) is not language.LanguageModel or lm.config.num_kv_shared_layers!=0 or
            lm.config.num_hidden_layers!=60 or getattr(lm.config,'enable_moe_block',False)):
        return decode,cache
    rounds=decode.__globals__['_mtp_rounds']
    normal=rounds.__globals__['_mtp_verify_target']
    layers=lm.model.layers
    stats=Stats(cache[-1].offset)
    local=list(cache)
    def transition(event,reason,width):
        # The scheduler has committed every preceding yield before starting
        # this verify. Capture its counter before dense reconstruction.
        emitted=getattr(request,'num_output_tokens',None)
        if type(emitted) is int and emitted>=0:
            logger.info('gemma4_metal_transition_v1 event=%s reason=%s width=%d emitted=%d',
                        event,reason,width,emitted)
    def retire_attention(reason,width):
        transition('fallback',reason,width)
    def verify(model,inputs,prompt_cache,*args,**kwargs):
        width=inputs.shape[1]
        if prompt_cache is not local:
            return normal(model,inputs,prompt_cache,*args,**kwargs)
        if stats.active and (stats.retired or width>4 or prompt_cache[-1].offset>=MAX
                             or (stats.rounds%64==0 and DISABLE.exists())):
            if not stats.retired:
                if width>4:
                    reason='verify_width'
                elif prompt_cache[-1].offset>=MAX:
                    reason='kv_limit'
                else:
                    reason='disabled'
                transition('fallback',reason,width)
            prompt_cache[:]=_dense(prompt_cache)
            stats.active=False
            stats.retired=True
            stats.log(logger,'fallback')
        if not stats.active and not stats.retired and width==4:
            history=drafter.accept_lens
            n=len(history)
            if (n>=8 and n%8==0 and sum(history[-8:])<=14 and
                    all(d==3 for d in drafter.draft_lens[-8:]) and
                    budget-(prompt_cache[-1].offset-stats.base)>=64):
                try:
                    if not _eligible(local,layers) or not ready() or DISABLE.exists():
                        raise ValueError('Not eligible')
                    staged=[_Packed(local[i],layers[i].self_attn,stats) for i in FULL]
                except Exception as exc:
                    stats.retired=True
                    stats.log(logger,'skip')
                    logger.info('gemma4_kv640_v2 bypass=%s',type(exc).__name__)
                else:
                    for i,c in zip(FULL,staged):local[i]=c
                    stats.active=True
                    stats.log(logger,'on')
                    transition('on','short_verify',width)
        if not stats.active:
            return normal(model,inputs,prompt_cache,*args,**kwargs)
        stats.last_begin=prompt_cache[-1].offset
        stats.last_width=width
        stats.rounds+=1
        # Scoped to the synchronous forward only. Standard caches always
        # delegate, even on a different thread. Never keep a hook over yield.
        orig=language.scaled_dot_product_attention
        hook=_dispatch(orig,retire_attention)
        language.scaled_dot_product_attention=hook
        try:
            return normal(model,inputs,prompt_cache,*args,**kwargs)
        finally:
            if language.scaled_dot_product_attention is hook:
                language.scaled_dot_product_attention=orig
    chosen=clone(decode,_mtp_rounds=clone(rounds,_mtp_verify_target=verify))
    request._g4_kv640_v2=stats
    return chosen,local

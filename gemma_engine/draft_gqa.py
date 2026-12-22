"""Single-worker 31B engine. Optimize only the width-four assistant forward."""
from pathlib import Path
from functools import wraps

counts = dict(fast=0, fallback=0)
_installed = False
_disable = Path(__file__).resolve().parents[1] / '.data/flags/disable-draft-gqa'

def reset():
    counts.update(fast=0, fallback=0)

def install():
    global _installed
    if _installed:
        return
    from omlx.speculative import gemma4_kv640_v2 as metal
    select = metal.select
    @wraps(select)
    def choose(*a, **kw):
        decode, cache = select(*a, **kw)
        if not _disable.exists():
            try:
                decode = adapt(decode, counts)
            except (KeyError, AttributeError, TypeError, ImportError):
                counts['fallback'] += 1
        return decode, cache
    metal.select = choose
    _installed = True


def adapt(decode,stats):
    import mlx.core as mx
    from mlx_vlm.models.gemma4 import language
    from omlx.speculative.gemma4_verify_v1 import clone
    from threading import get_ident
    rounds=decode.__globals__['_mtp_rounds']
    rng=rounds.__globals__['_SpeculativeSamplerRNG']
    class DraftOnly(rng):
        def draft_tokens(self,fn,*a,**kw):
            # (bonus, hidden, cache, block_size, sampler). Never alter wide verification.
            if len(a)<4 or type(a[3]) is not int or a[3]!=4 or stats['fallback']:
                return super().draft_tokens(fn,*a,**kw)
            original=language.scaled_dot_product_attention
            owner=get_ident()
            def attention(queries,keys,values,cache,scale,mask,sinks=None):
                if (owner==get_ident() and mask is None and sinks is None and cache is None
                      and scale==1. and queries.shape==(1,32,1,512) and isinstance(keys,mx.array)
                      and isinstance(values,mx.array) and keys.shape==values.shape
                      and keys.shape[:2]==(1,4) and keys.shape[-1]==512
                      and queries.dtype==keys.dtype==values.dtype==mx.bfloat16
                      and 8192<=keys.shape[2]<=65536):
                    # One position and eight heads per KV group, same visibility.
                    q=queries.reshape(1,4,8,512)
                    try:
                        out=mx.fast.scaled_dot_product_attention(q,keys,values,scale=1.)
                    except (TypeError,ValueError):
                        stats['fallback']+=1
                        return original(queries,keys,values,cache=cache,scale=scale,mask=mask,sinks=sinks)
                    stats['fast']+=1
                    return out.reshape(queries.shape)
                return original(queries,keys,values,cache=cache,scale=scale,mask=mask,sinks=sinks)
            language.scaled_dot_product_attention=attention
            try:return super().draft_tokens(fn,*a,**kw)
            finally:language.scaled_dot_product_attention=original
    return clone(decode,_mtp_rounds=clone(rounds,_SpeculativeSamplerRNG=DraftOnly))

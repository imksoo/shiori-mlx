"""Bounded in-process comparison. Only counts, positions and fixed roles leave RAM."""
from array import array
from collections import deque
from hashlib import blake2b
from secrets import token_bytes
from threading import local
from time import perf_counter
import json

def shared(a,b):
    lo,hi=0,min(len(a),len(b))//16
    while lo<hi:
        n=(lo+hi+1)//2
        s=slice(16*(n-1),16*n)
        if a[s]==b[s]:lo=n
        else:hi=n-1
    return lo

def delta(a,b):
    i=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
    return i if i<max(len(a),len(b)) else -1

def role_map(tok,ids):
    # Use structural markers only. Never decode request token IDs.
    starts={}
    for marker,role in [('<|turn>user','user'),('<|turn>model','assistant'),
                        ('<|turn>system','system'),('<|tool_call>','assistant'),
                        ('<|tool_response>','tool'),('<|tool>','definitions'),
                        ('<tool_response|>','assistant'),('<turn|>','boundary')]:
        seq=tok.encode(marker,add_special_tokens=False)
        if seq:starts.setdefault(seq[0],[]).append((list(seq),role))
    spans=[]
    for i,v in enumerate(ids):
        for seq,r in starts.get(v,()):
            if ids[i:i+len(seq)]==seq:
                spans.append((i,r))
                break
    return spans

def at(spans,n):
    return next((r for i,r in reversed(spans) if i<=n),'unknown')

class History:
    def __init__(self):
        self.key=token_bytes(32)
        self.rows=deque(maxlen=32)

    def stamp(self,x):
        return blake2b(x,key=self.key,digest_size=16).digest()

    def obj(self,x):
        return self.stamp(json.dumps(x,ensure_ascii=True,separators=(',',':')).encode())

    def measure(self,raw,processed,rawtools,tools,ids,tok,block):
        start=perf_counter()
        ids=list(ids)
        raw_ids=array('I',ids).tobytes()
        h=blake2b(key=self.key,digest_size=16)
        # Each digest commits to the whole prefix. Binary search for exact LCP.
        chain=bytearray()
        for i in range(0,len(raw_ids),4):
            h.update(raw_ids[i:i+4])
            chain.extend(h.copy().digest())
        spans=role_map(tok,ids)
        roles=[m['role'] for m in raw]
        curr=(list(map(self.obj,raw)),list(map(self.obj,processed)),roles,chain,
              self.obj(rawtools),self.obj(tools),spans)
        out={'diag_version':1,'diag_window':len(self.rows),'diag_block':block,
             'diag_first_user_offset':next((i for i,r in spans if r=='user'),-1)}
        def compare(old,dist):
            a,b,prev,c,rt,pt,prior_spans=old
            i,j=delta(a,curr[0]),delta(b,curr[1])
            last=max((k for k,r in enumerate(prev) if r=='assistant'),default=-1)
            n=shared(c,chain)
            old_len=len(c)//16
            return dict(distance=dist,previous_tokens=old_len,
                messages_delta=len(raw)-len(prev),fewer=int(len(raw)<len(prev)),
                last_assistant=last+1,raw_first=i+1,processed_first=j+1,
                raw_role=roles[i] if 0<=i<len(roles) else 'none',
                previous_role=prev[i] if 0<=i<len(prev) else 'none',
                processed_role=processed[j]['role'] if 0<=j<len(processed) else 'none',
                before_last_assistant=int(i<last) if min(i,last)>=0 else -1,
                raw_tools_changed=int(rt!=curr[4]),tools_changed=int(pt!=curr[5]),
                shared=n,first_token=n+1 if n<max(old_len,len(ids)) else 0,
                token_role=at(spans,n) if n<len(ids) else 'end',
                previous_token_role=at(prior_spans,n) if n<old_len else 'end',
                grid_floor=n//block*block,grid_remainder=n%block)
        if self.rows:
            refs=list(enumerate(reversed(self.rows),1))
            out['diag_prev']=compare(self.rows[-1],1)
            for key,minimum in [('diag_best',0),('diag_long',max(20000,len(ids)//2))]:
                candidates=[(d,x) for d,x in refs if len(x[3])//16>=minimum]
                if candidates:
                    d,x=max(candidates,key=lambda pair:shared(pair[1][3],chain))
                    out[key]=compare(x,d)
        out['diag_ms']=round((perf_counter()-start)*1000,2)
        return out,curr,self.stamp(raw_ids)

class Probe:
    def __init__(self,cache,history):
        self.history=history
        self.block=cache.paged_cache.block_size
        self.tls=local()
        self.evicted=deque(maxlen=4096)
        self.reset()
        tier=cache.paged_ssd_cache
        fetch,restore,read=cache.fetch_cache,cache.reconstruct_cache,tier.load_block_with_metadata
        evict=tier._handle_hot_cache_eviction
        def on_evict(key,*a,**kw):
            self.evicted.append(key)
            return evict(key,*a,**kw)
        def on_fetch(*a,**kw):
            result=fetch(*a,**kw)
            try:
                if self.expected is not None:
                    ids=a[1] if len(a)>1 else kw['tokens']
                    exact=self.history.stamp(array('I',ids).tobytes())==self.expected
                    self.metrics['kv_lookups']+=1
                    if exact and self.table is None and 'kv_index_tokens' not in self.metrics:
                        self.table=result[0]
                        self.metrics.update(kv_index_tokens=self.table.num_tokens if self.table else 0,
                            kv_read_tokens=0,kv_restored_tokens=0,kv_failed_reads=0,kv_miss_evicted=0)
            except Exception:self.metrics['kv_diag_error']=1
            return result
        def on_read(*a,**kw):
            result=read(*a,**kw)
            try:
                state=getattr(self.tls,'state',None)
                if state is not None:
                    key=a[0] if a else kw['block_hash']
                    if result[0] is None:
                        self.metrics['kv_failed_reads']+=1
                        self.metrics['kv_miss_evicted']=int(key in self.evicted)
                    elif not self.metrics['kv_failed_reads']:
                        self.metrics['kv_read_tokens']+=state.pop(key,0)
            except Exception:self.metrics['kv_diag_error']=1
            return result
        def on_restore(table,*a,**kw):
            if table is not self.table or table is None:return restore(table,*a,**kw)
            try:
                blocks=cache.paged_cache.allocated_blocks
                self.tls.state={blocks[i].block_hash:blocks[i].token_count for i in table.block_ids}
            except Exception:self.metrics['kv_diag_error']=1
            try:
                result=restore(table,*a,**kw)
            finally:self.tls.state=None
            try:self.metrics['kv_restored_tokens']=table.num_tokens if result is not None else 0
            except Exception:self.metrics['kv_diag_error']=1
            return result
        tier._handle_hot_cache_eviction=on_evict
        tier.load_block_with_metadata=on_read
        cache.fetch_cache=on_fetch
        cache.reconstruct_cache=on_restore

    def reset(self):
        self.table=self.expected=self.pending=None
        self.metrics={'kv_lookups':0}

    def begin(self,*args):
        self.reset()
        out,self.pending,self.expected=self.history.measure(*args,self.block)
        return out

    def finish(self,row):
        row.update(self.metrics)
        if 'kv_index_tokens' in self.metrics and self.pending is not None:
            self.history.rows.append(self.pending)
            if 'diag_best' in row:
                row['kv_shared_minus_cached']=row['diag_best']['shared']-row['cached_tokens']
        self.reset()

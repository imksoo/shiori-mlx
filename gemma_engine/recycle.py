"""Reclaim only unreferenced index entries with no backing payload."""
def reclaim(pool, storage, reserve=132):
    with pool._lock:
        left = pool.free_block_queue.num_free_blocks + pool.max_blocks - pool._current_allocated_count
        if left >= reserve:
            return 0
        idle = [(b.block_id,b.block_hash,b.last_access)
                for b in pool.allocated_blocks.values()
                if not b.is_null and b.ref_count == 0 and b.next_free_block is None and b.block_hash]
    count=0
    for i,key,stamp in sorted(idle,key=lambda c:c[2]):
        if storage.has_block(key):
            continue
        with pool._lock:
            block=pool.allocated_blocks.get(i)
            if (block is None or block.is_null or block.ref_count!=0 or block.block_hash!=key
                    or block.last_access!=stamp or block.next_free_block is not None):
                continue
            count+=int(pool.evict_block_permanently(i))
        if count+left>=reserve:break
    return count

def install(scheduler):
    # Both lookup (cold registration) and store allocate from this pool.
    pool=scheduler.paged_cache_manager
    storage=scheduler.paged_ssd_cache_manager
    cache=scheduler.block_aware_cache
    store=cache.store_cache
    counts=dict(meta_reclaimed=0,meta_errors=0,meta_starved=0)
    def prepare():
        try:
            counts['meta_reclaimed']+=reclaim(pool,storage)
        except Exception:
            counts['meta_errors']+=1
    fetch=cache.fetch_cache
    def lookup(*args,**kwargs):
        prepare()
        return fetch(*args,**kwargs)
    cache.fetch_cache=lookup
    def save(*args,**kwargs):
        prepare()
        result=store(*args,**kwargs)
        with pool._lock:
            left=pool.free_block_queue.num_free_blocks+pool.max_blocks-pool._current_allocated_count
            counts['meta_free']=left
            counts['meta_starved']+=int(left==0)
        return result
    cache.store_cache=save
    return counts

def install_cleanup(scheduler, counts):
    pool=scheduler.paged_cache_manager
    cache=scheduler.block_aware_cache
    clear=cache.clear_request_entry
    worker=scheduler._async_store_cache_worker
    counts['meta_worker_cleanup']=0

    def finish(request_id):
        # The scheduler calls clear only after releasing or detaching the table.
        # Do not decrement shared blocks a second time.
        pool.detach_block_table(request_id)
        return clear(request_id)

    def guarded_worker(request_id,*args,**kwargs):
        try:
            return worker(request_id,*args,**kwargs)
        finally:
            # Upstream catches store errors internally, skipping finish().
            # Only the worker owns this id until the future resolves.
            discard_failed(request_id)

    def discard_failed(request_id):
        with pool._lock:
            table=pool.detach_block_table(request_id)
            if table is not None:
                # Includes new, uncommitted entries without hashes. Drop our
                # reference; never remove a block held by another request.
                for bid in table.block_ids:
                    pool.free_block(bid)
                counts['meta_worker_cleanup']+=1
        if table is not None:
            clear(request_id)

    requeue=getattr(scheduler,'_store_for_memory_requeue',None)
    if requeue is not None:
        def guarded_requeue(request):
            key=f"{request.request_id}#requeue{request.memory_requeues}"
            try:
                return requeue(request)
            finally:
                discard_failed(key)
        scheduler._store_for_memory_requeue=guarded_requeue
    cache.clear_request_entry=finish
    scheduler._async_store_cache_worker=guarded_worker
    # Take immutable ids and hashes before another thread can recycle an id.
    find=pool.find_shared_prefix
    def snapshot(*args,**kwargs):
        with pool._lock:
            return find(*args,**kwargs)
    pool.find_shared_prefix=snapshot

def install_tail_limit(pool, counts):
    import sys
    limit=sys.modules[type(pool).__module__]._TAIL_INDEX_MAX_PARENTS
    register=pool.register_tail_block
    counts['meta_tail_drops']=0
    def bounded(parent_hash,tail_hash,token_count,shared=False):
        with pool._lock:
            index=pool._tail_index
            if token_count>0 and parent_hash not in index and len(index)>=limit:
                old=index.pop(next(iter(index)))
                pool._shared_tails.difference_update(old)
                counts['meta_tail_drops']+=1
            return register(parent_hash,tail_hash,token_count,shared=shared)
    pool.register_tail_block=bounded

def snapshot(pool,counts):
    with pool._lock:
        free=pool.free_block_queue.num_free_blocks+pool.max_blocks-pool._current_allocated_count
        return dict(counts,meta_free=free,meta_used=pool.max_blocks-free,
                    meta_capacity=pool.max_blocks,meta_tables=len(pool.request_tables),
                    meta_tail_parents=len(pool._tail_index),
                    meta_active_refs=sum(b.ref_count for b in pool.allocated_blocks.values() if not b.is_null))

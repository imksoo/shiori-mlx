"""Make room for an extending Gemma prefix before the LRU drops its new tip."""
from dataclasses import replace

LOCAL = tuple(f"layer_{i}_state_{p}" for i in range(60) if i%6 != 5 for p in (0,1))
LAYOUT = tuple("KVCache" if i%6==5 else "RotatingKVCache" for i in range(60))


class Chain:
    def __init__(self, manager):
        self.m = manager
        self.b = manager._hot_cache_budget
        self.counts = dict(chain_trimmed=0, chain_saved_bytes=0, chain_errors=0,
                           chain_disk_copies=0)
        put = manager._hot_cache_put

        def insert(block_hash, entry):
            if entry.get("dirty",True):
                try:
                    self.make_room(block_hash,entry)
                except Exception:
                    self.counts["chain_errors"] += 1
            return put(block_hash, entry)
        manager._hot_cache_put = insert

    def make_room(self, key, incoming):
        m,b = self.m,self.b
        if not m._gemma4_reuse_only or tuple(incoming.get("layer_cache_types") or ())!=LAYOUT:
            return
        required = m._hot_cache_entry_size(incoming)
        if required <= b.remaining_bytes:
            return
        # Work only on this insertion's ancestors. Keep the two newest
        # complete restore points, branch points and periodic checkpoints.
        parent = incoming["block_metadata"].parent_hash
        candidates = []
        full = 0
        for _ in range(130):
            if parent is None or parent == key:
                break
            with m._hot_cache_lock:
                entry = m._hot_cache.get(parent)
            info = entry["block_metadata"] if entry else m._index.get(parent)
            if info is None:
                break
            if entry and info.token_count==1024 and not info.tail_terminal:
                raw = entry.get("tensors_raw") or {}
                if (tuple(entry.get("layer_cache_types") or ())==LAYOUT and
                    all(k in raw and len(raw[k][2])==4 for k in LOCAL)):
                    full += 1
                    if full>2 and info.parent_hash is not None:
                        candidates.append(parent)
            parent = info.parent_hash
        for k in reversed(candidates):
            if b.remaining_bytes >= required:
                break
            self.reduce(k)

    def reduce(self,key):
        m,b = self.m,self.b
        with b._lock:
            if key in getattr(m, "_kv_claimed", ()):
                return
            idx = (id(m),key)
            node = b._entries.get(idx)
            if node is None or b._children.get(idx,0)!=1:
                return
            with m._hot_cache_lock:
                entry = m._hot_cache.get(key)
                if not entry or entry.get("staging"):
                    return
                meta = entry["block_metadata"]
                old = m._hot_cache_entry_size(entry)
                if node.size_bytes != old:
                    return
                clean = not entry.get("dirty",True)
            if clean:
                # Drop just the duplicate RAM copy. Keep disk and prefix index.
                disk = m._index.get(key)
                if (disk is None or disk.parent_hash != meta.parent_hash
                        or not disk.file_path.is_file() or not m._is_compatible_block(disk)):
                    return
                if m._hot_cache_remove(key,update_budget=False) is not None:
                    b._pop(idx)
                    self.counts["chain_disk_copies"] += 1
                    self.counts["chain_saved_bytes"] += old
                return
            if m._index.contains(key) or m._pending_write_buffer_get(key) is not None:
                return
            # Preserve a sparse rewind grid. The standard restoration path
            # rolls back to a complete snapshot on shorter/edited inputs.
            states = meta.layer_meta_states
            if not states or not states[0] or len(states[0])<3:
                return
            offset=int(states[0][2])
            # Protect the first user/tool boundary region and sparse fallback
            # positions. Branch points and the two latest full states are
            # already protected independently of token position.
            if offset<=0 or offset % 16384==0 or offset in (19456,20480,22528):
                return
            raw = entry["tensors_raw"].copy()
            if tuple(entry["layer_cache_types"])!=LAYOUT or not all(
                    k in raw and len(raw[k][2])==4 for k in LOCAL):
                return
            # Same one-element sentinel as BlockAwarePrefixCache. Keep
            # all global tensors byte-identical; never edit in-flight copies.
            for k in LOCAL:
                raw[k]=(bytes(4),"F32",[1])
            updated = dict(entry,tensors_raw=raw,_kv_generation=object())
            size = m._hot_cache_entry_size(updated)
            saved = old-size
            if saved<=0:
                return
            updated["block_metadata"]=replace(meta,file_size=meta.file_size-saved)
            with m._hot_cache_lock:
                if m._hot_cache.get(key) is not entry or not entry.get("dirty",True):
                    return
                m._hot_cache[key]=updated
                m._hot_cache_total_bytes-=saved
                node.size_bytes=size
                b._total_bytes-=saved
            self.counts["chain_trimmed"]+=1
            self.counts["chain_saved_bytes"]+=saved

"""Change the hot tier only. No data, hashes or keys in telemetry."""
from . import GIB
from .chain import Chain


def hot_ceiling(base_gib, total):
    # Enable one elastic step on the 128 GiB host. Keep custom budgets fixed.
    return 24 if base_gib == 20 and total >= 128 * GIB else base_gib


class Elastic:
    def __init__(self, manager, maximum=48, recent=True, pressure_level=None):
        self.pressure_level = pressure_level
        self.manager = manager
        self.chain = None
        self.budget = b = manager._hot_cache_budget
        self.base = b.max_bytes
        self.maximum = maximum * GIB
        self.last_tip = None
        self.recent = set()
        self.age = 0
        self.enabled = recent
        self.stats = dict(recent_saved=0, skipped=0, skipped_bytes=0, retained=0, size_errors=0)
        self._old = b._oldest
        original_put = b.put
        if recent:
            def put(owner, block_hash, size_bytes, parent_hash=None):
                with b._lock:
                    self.last_tip = (id(owner),block_hash)
                    return original_put(owner,block_hash,size_bytes,parent_hash)
            b.put = put
            b._oldest = self.oldest

    def oldest(self, protected):
        b = self.budget
        default = self._old(protected)
        if default is None or not self.enabled:
            return default
        # Prefer the latest restored prefix to one-shot branches, but never
        # pin all RAM. Retain at least one leaf from a second branch if possible.
        leaves = [k for k in b._entries if k not in b._children and k[1] not in protected]
        if default[1] in self.recent:
            for k in leaves:
                if k[1] not in self.recent and k != self.last_tip:
                    self.stats["recent_saved"] += 1
                    return k
        return default

    def tune(self, available, pressure=False, *, grow=True):
        measured_pressure = self.pressure_level and self.pressure_level()
        b = self.budget
        with b._lock:
            used = b._total_bytes
            cap = b.max_bytes
            if pressure or available < 24*GIB or measured_pressure:
                cap = self.base
            elif grow and used >= cap - 2*GIB and available >= 36*GIB:
                cap = min(self.maximum, cap + 4*GIB)
            b.max_bytes = cap
        if cap < used:
            b.shrink_to(cap)
        return cap

    def adjust(self, hard_limit, *, grow=True):
        import psutil
        import mlx.core as mx
        available = psutil.virtual_memory().available
        headroom = hard_limit - mx.get_active_memory()
        self.tune(available, pressure=headroom < 12*GIB,
                  grow=grow and headroom >= 20*GIB)
        if grow:
            with self.budget._lock:
                self.age += 1
                if self.age > 4:
                    self.recent.clear()
        return {"ram_available_bytes": available, "ram_headroom_bytes": headroom}

    def snapshot(self):
        b = self.budget
        return {**(self.chain.counts if self.chain else {}), "ram_ceiling_bytes": self.maximum,
                "ram_limit_bytes": b.max_bytes, "ram_hot_bytes": b.total_bytes,
                "ram_recent_saved_total": self.stats["recent_saved"],
                "ram_recent_blocks": len(self.recent),
                "ram_restore_skipped_total": self.stats["skipped"],
                "ram_restore_skipped_bytes_total": self.stats["skipped_bytes"],
                "ram_restore_retained_total": self.stats["retained"],
                "ram_restore_size_errors": self.stats["size_errors"],
                "ram_tracking_errors": self.stats.get("tracking_errors", 0)}

    def guard_reads(self):
        """Read through without evicting unread blocks on a full RAM tier.

        The single MLX worker serializes promotions, KV insertion and resizing.
        The SSD writer does not insert into the hot tier. Avoid holding budget
        locks across Metal copies or the manager's own locks.
        """
        manager = self.manager
        disk = manager._promote_to_hot_cache
        pending = manager._promote_pending_write_to_hot_cache

        def promote(fn, payload, args):
            try:
                size = (sum(a.nbytes for a in payload.values()) if fn is disk
                        else manager._hot_cache_entry_size(payload))
            except Exception:
                # The caller already has usable KV. Never invalidate its file
                # because an optional RAM copy could not be sized.
                self.stats["size_errors"] += 1
                return False
            if (size > self.budget.remaining_bytes or
                    (self.pressure_level and self.pressure_level())):
                self.stats["skipped"] += 1
                self.stats["skipped_bytes"] += size
                return False
            retained = fn(*args)
            if retained:
                self.stats["retained"] += 1
            return retained

        def from_disk(block_hash, arrays, file_metadata, metadata):
            return promote(disk, arrays, (block_hash, arrays, file_metadata, metadata))

        def from_pending(block_hash, entry):
            return promote(pending, entry, (block_hash, entry))

        manager._promote_to_hot_cache = from_disk
        manager._promote_pending_write_to_hot_cache = from_pending

    def instrument(self, scheduler):
        self.guard_reads()
        self.chain = Chain(self.manager)
        cache = scheduler.block_aware_cache
        blocks = scheduler.paged_cache_manager
        restore = cache.reconstruct_cache

        def remember_restored(table, *args, **kwargs):
            result = restore(table, *args, **kwargs)
            if result is not None:
                try:
                    keys = []
                    remaining = table.num_tokens
                    for bid in table.block_ids:
                        block = blocks.allocated_blocks[bid]
                        if block.token_count > remaining or not block.block_hash:
                            break
                        keys.append(block.block_hash)
                        remaining -= block.token_count
                    self.remember(keys)
                except Exception:
                    self.stats["tracking_errors"] = self.stats.get("tracking_errors", 0) + 1
            return result
        cache.reconstruct_cache = remember_restored

    def remember(self, keys):
        with self.budget._lock:
            if len(keys) >= max(2, len(self.recent)):
                self.recent = set(keys)
                self.age = 0

"""Pin the confirmed RAM generation, not the memory backing its tensors.

The single SSD worker consumes lists of block hashes. Its prefix planner and
writer each look up RAM independently. In that interval the chain trimmer may
replace a full checkpoint with a global-only block under the same hash.
"""
from threading import local
from types import MappingProxyType


class _Confirmed(list):
    """Compatible with the pinned writer queue. Tickets never retain payloads."""
    def __init__(self, keys, generations):
        super().__init__(keys)
        self.generations = MappingProxyType(generations)


def install_versions(manager, install_gate):
    """Install around Runtime._install_write_gate before accepting requests."""
    if not manager._gemma4_reuse_only or hasattr(manager, '_kv_claimed'):
        raise RuntimeError('unexpected KV writer configuration')
    budget = manager._hot_cache_budget
    manager._kv_claimed = claimed = set()
    manager._kv_stale_writes = 0
    writer = local()
    put = manager._hot_cache_put
    confirm = manager.confirm_gemma4_reuse
    enqueue = manager._enqueue_ssd_write

    def publish(block_hash, entry):
        # A repeated publication gets a different ticket even when the source
        # dictionary came from a pending write. Chain.reduce replaces its own.
        return put(block_hash, dict(entry, _kv_generation=object()))

    def schedule(chain):
        with manager._hot_cache_lock:
            versions = {key: entry['_kv_generation'] for key in chain
                        if (entry := manager._hot_cache.get(key)) is not None
                        and '_kv_generation' in entry}
        return confirm(_Confirmed(chain, versions))

    def current(key, entry):
        expected = getattr(writer, 'generations', {}).get(key)
        live = manager._hot_cache.get(key)
        return (expected is not None and expected is entry.get('_kv_generation')
                and live is not None and expected is live.get('_kv_generation')
                and live['block_metadata'] is entry['block_metadata']
                and live['tensors_raw'] is entry['tensors_raw']
                and live.get('dirty', True))

    def signed(block_hash, entry, *, blocking=False, confirmed_reuse=False):
        # This check follows the budget reservation and checksum. Do not hold
        # any cache lock during I/O. Chain.reduce consults claimed under the
        # same budget lock, closing the gap to pending-buffer registration.
        with budget._lock, manager._hot_cache_lock:
            if (not confirmed_reuse or block_hash in claimed
                    or not current(block_hash, entry)):
                manager._kv_stale_writes += 1
                return False
            claimed.add(block_hash)
        try:
            return enqueue(block_hash, entry, blocking=blocking, confirmed_reuse=True)
        finally:
            with budget._lock:
                claimed.discard(block_hash)

    manager._hot_cache_put = publish
    manager.confirm_gemma4_reuse = schedule
    manager._enqueue_ssd_write = signed
    install_gate(manager)
    persist = manager._persist_gemma4_reuse
    reserve = manager._enqueue_ssd_write

    def persist_version(chain):
        # usable_prefix slices the list, so preserve tickets on the synchronous
        # worker stack. A missing ticket fails closed at admission.
        writer.generations = getattr(chain, 'generations', {})
        try:
            return persist(chain)
        finally:
            del writer.generations

    def admit(block_hash, entry, *, blocking=False, confirmed_reuse=False):
        if not confirmed_reuse:
            return False
        with manager._hot_cache_lock:
            if not current(block_hash, entry):
                manager._kv_stale_writes += 1
                return False
        return reserve(block_hash, entry, blocking=blocking, confirmed_reuse=True)

    manager._persist_gemma4_reuse = persist_version
    manager._enqueue_ssd_write = admit

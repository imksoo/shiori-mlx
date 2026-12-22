"""Verify persisted text KV before decode or promotion. No user data in metrics.

These hooks apply only to the dedicated manager in the pinned runtime. Its RAM
and pending paths build temporary arrays from immutable byte strings. Its SSD
paths call mx.load and never go through _arrays_from_tensors_raw.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Lock, local
from types import SimpleNamespace

import xxhash

FIELD = "kv_xxh3_v1"
# Comma, quotes, key, colon and 32 hex characters, rounded to 8 byte alignment.
HEADER_ALLOWANCE = (len(FIELD) + 6 + 32 + 7) // 8 * 8
NAMES = {f"layer_{i}_state_{j}": i % 6 != 5 for i in range(60) for j in (0, 1)}
STATS = ("checked", "rejected", "unsigned", "invalidated", "retire_error", "written", "write_error")


def _digest(item):
    buf, dtype, shape = item
    view = memoryview(buf)
    if not view.c_contiguous:
        raise ValueError("unexpected strides")
    return dtype, tuple(shape), view.nbytes, xxhash.xxh3_128_hexdigest(view.cast("B"))


def digest(raw, metadata, pool=None):
    keys = sorted(raw)
    if raw.keys() != NAMES.keys():
        raise ValueError("unexpected tensor set")
    data = (raw[k] for k in keys)
    result = map(_digest, data) if pool is None else pool.map(_digest, data)
    unsigned = {k: v for k, v in metadata.items() if k != FIELD}
    manifest = [FIELD, unsigned, list(zip(keys, result, strict=True))]
    return xxhash.xxh3_128_hexdigest(json.dumps(
        manifest, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def _tagged(header, key):
    if not isinstance(header, dict) or header.get('block_hash') != key.hex():
        return False
    tag = header.get(FIELD)
    return (isinstance(tag, str) and len(tag) == 32 and
            all(c in '0123456789abcdef' for c in tag))


def _candidate(info, manager):
    """Filter out old files before first use. This never certifies the payload."""
    key = info.block_hash
    try:
        path = info.file_path
        if (path != manager._get_file_path(key) or path.is_symlink()
                or path.parent.is_symlink()):
            return False
        with path.open("rb") as src:
            length = int.from_bytes(src.read(8), "little")
            if not 0 < length <= 1 << 20:
                return False
            header = json.loads(src.read(length))
        return isinstance(header, dict) and _tagged(header.get("__metadata__"), key)
    except (ValueError, OSError, TypeError, IndexError, RecursionError):
        return False


def loaded_views(arrays, mx):
    # Enforce a bound before materializing even a single lazy array. Compare
    # BF16 as raw bits, never through a conversion to a different precision.
    if arrays.keys() != NAMES.keys():
        raise ValueError("unexpected tensor set")
    views = {}
    for name, a in arrays.items():
        local_layer = NAMES[name]
        shape = a.shape
        if local_layer and shape == (1,) and a.dtype == mx.float32:
            views[name] = a, "F32", shape
            continue
        if not (local_layer and shape == (1,)):
            h, d = (16, 256) if local_layer else (4, 512)
            if len(shape) != 4 or not 0 < shape[2] <= 1024 or shape != (1,h,shape[2],d):
                raise ValueError("unexpected shape")
        if a.dtype != mx.bfloat16:
            raise ValueError("unexpected dtype")
        views[name] = a.view(mx.uint16), "BF16", shape
    mx.eval(*(a for a, _, _ in views.values()))
    return {k: (memoryview(a), d, s) for k, (a, d, s) in views.items()}


class SSDIntegrity:
    def __init__(self):
        self.pool = ThreadPoolExecutor(4, thread_name_prefix="kv-bytes")
        self._lock = Lock()
        self._counts = Counter()

    def close(self):
        self.pool.shutdown(wait=True)

    def _count(self, name):
        with self._lock:
            self._counts[name] += 1

    def snapshot(self):
        with self._lock:
            return {"kv_ssd_" + name + "_total": self._counts[name] for name in STATS}

    def write(self, store, key, entry, blocking):
        # Only for admitted writes. Sign a private header *before* pending
        # registration. Keep block_metadata identity for _finish_write.
        try:
            h = entry["file_metadata"]
            raw = entry["tensors_raw"]
            if h.get("block_hash") != key.hex() or any(type(a[0]) is not bytes for a in raw.values()):
                raise ValueError("invalid raw entry")
            copy = dict(entry, file_metadata={**h, FIELD: digest(raw, h, self.pool)})
        except Exception:
            self._count("write_error")
            return False
        ok = store(key, copy, blocking=blocking, confirmed_reuse=True)
        self._count("written" if ok else "write_error")
        return ok

    def _verify(self, key, arrays, header, mx):
        try:
            if _tagged(header, key) and header[FIELD] == digest(loaded_views(arrays, mx), header, self.pool):
                self._count("checked")
                return True
        except Exception:
            # Do not propagate a verification failure into the vendor loader's
            # exception path, which unlinks the file.
            pass
        self._count("rejected")
        return False

    def _retire(self, cache, manager, key, info):
        # A secondary bookkeeping error must not cause an unlink or let
        # a rejected payload through. Every subsequent read still verifies.
        try:
            self._drop_index(cache, manager, key, info)
        except Exception:
            self._count("retire_error")

    def _drop_index(self, cache, manager, key, info):
        # Avoid discarding a replacement, a buffered write or an independent
        # RAM entry. Preserve the directory's capacity accounting and LRU.
        if info is None:
            return
        with manager._write_commit_lock, manager._pending_write_hashes_lock, manager._index._lock:
            if key in manager._pending_write_buffers or manager._index.get(key) is not info:
                return
            manager._index.remove(key)
            manager._directory_index.add(info)
        self._count("invalidated")
        pages = cache.paged_cache
        block = pages.cached_block_hash_to_block.get_block(key)
        if block is not None:
            pages.cached_block_hash_to_block.pop(key, block.block_id)
            pages._notify_hash_dropped(key)

    def install(self, scheduler):
        import mlx.core as mx
        manager = scheduler.paged_ssd_cache_manager
        cache = scheduler.block_aware_cache
        if (not manager._gemma4_reuse_only or not manager._hot_cache_enabled
                or manager._hot_cache_write_through):
            raise RuntimeError("Unexpected SSD persistence mode")
        # No requests are admitted to this backend during installation.
        for info in manager._index.get_all_metadata():
            if not _candidate(info, manager):
                cache._forget_incompatible_ssd_block(info.block_hash)
                if manager._index.get(info.block_hash) is not None:
                    raise RuntimeError("Failed to exclude unsigned KV")
                self._count("unsigned")
        manager._directory_index.sort_lru_by_last_access()

        tls = local()
        restore_raw = manager._arrays_from_tensors_raw
        unpack = manager._reconstruct_cache_data
        promote = manager._promote_to_hot_cache

        def wrap(load):
            def read(block_hash, *args, **kwargs):
                prior = getattr(tls, "read", None)
                tls.read = SimpleNamespace(key=block_hash, info=manager._index.get(block_hash),
                                           memory=None, verified=None)
                try:
                    return load(block_hash, *args, **kwargs)
                finally:
                    tls.read = prior
            return read

        def from_memory(*args, **kwargs):
            arrays = restore_raw(*args, **kwargs)
            state = getattr(tls, "read", None)
            if state is not None:
                state.memory = arrays
            return arrays

        def decode(arrays, file_metadata, num_layers, layer_cache_types=None):
            state = getattr(tls, "read", None)
            if state is None or arrays is None:
                self._count("rejected")
                return None
            if state.memory is not arrays:
                if not self._verify(state.key, arrays, file_metadata, mx):
                    self._retire(cache, manager, state.key, state.info)
                    return None
                state.verified = arrays
            return unpack(arrays, file_metadata, num_layers, layer_cache_types)

        def retain(block_hash, arrays, file_metadata, metadata):
            state = getattr(tls, "read", None)
            # preload_matched_blocks skips decode. It must check the same
            # arrays before any of their bytes can enter the hot tier.
            if state is None or state.key != block_hash or state.verified is not arrays:
                if not self._verify(block_hash, arrays, file_metadata, mx):
                    self._retire(cache, manager, block_hash, metadata)
                    return False
            return promote(block_hash, arrays, file_metadata, metadata)

        manager.load_block = wrap(manager.load_block)
        manager.load_block_with_metadata = wrap(manager.load_block_with_metadata)
        manager._arrays_from_tensors_raw = from_memory
        manager._reconstruct_cache_data = decode
        manager._promote_to_hot_cache = retain

"""Validate the existing oMLX hash chain on the single-request text path.

Read metadata that travels with the requested arrays. Never open a file,
evaluate a tensor, write a digest, or retain an input after admission.
"""
import json
from .layout import WINDOW, valid_dtype
from .chain import LAYOUT
from .strict_snapshot import _matches


def _snapshot(pages, table, rid):
    """Copy only immutable metadata under the manager's allocation lock."""
    with pages._lock:
        if (table is None or table.request_id != rid or pages.request_tables.get(rid) is not table
                or not table.block_ids or len(set(table.block_ids)) != len(table.block_ids)):
            return None
        blocks = []
        for bid in table.block_ids:
            b = pages.allocated_blocks.get(bid)
            if (type(bid) is not int or b is None or b.block_id != bid
                    or b.is_null or b.ref_count <= 0):
                return None
            blocks.append((bid, b.token_count, b.block_hash))
        return tuple(blocks)


def _block_layout(data, size, end, bf16):
    # Intermediate rotating layers can be placeholders. The last *used*
    # checkpoint must still pass the full post-reconstruction layer check.
    if not isinstance(data, (list, tuple)) or len(data) != 60:
        return 'length'
    buffers = set()
    for i, pair in enumerate(data):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return 'buffer'
        k, v = pair
        shape = getattr(k, 'shape', None)
        if not isinstance(shape, tuple) or shape != getattr(v, 'shape', None):
            return 'buffer'
        local = i % 6 != 5
        if local and shape == (1,):
            continue
        if len(shape) != 4 or shape[2] != (min(end, WINDOW) if local else size):
            return 'buffer'
        if (shape[0], shape[1], shape[3]) != ((1,16,256) if local else (1,4,512)):
            return 'heads'
        if not valid_dtype(k, v, bf16):
            return 'dtype'
        for t in pair:
            if id(t) in buffers:
                return 'buffer'
            buffers.add(id(t))
    return None


def _metadata(rows):
    """Freeze JSON lists and index tuples before comparing both sources."""
    if not isinstance(rows, (list, tuple)) or len(rows) != 60:
        raise ValueError('incomplete layer metadata')
    result = []
    for row in rows:
        if (not isinstance(row, (tuple, list))
                or any(type(v) not in (int, str) for v in row)):
            raise ValueError('invalid layer metadata')
        result.append(tuple(row))
    return tuple(result)


def _index_agrees(meta, rows, strict):
    if 'layer_cache_types' in meta or strict:
        types = meta.get('layer_cache_types')
        if not isinstance(types, (list, tuple)) or tuple(types) != LAYOUT:
            return False
    if rows is None:
        return not strict and 'layer_meta_states' not in meta
    try:
        return _metadata(meta.get('layer_meta_states')) == rows
    except ValueError:
        return False


class Proof:
    def __init__(self, q):
        self.q = q
        self.table = None
        self.blocks = ()
        self.loaded = 0
        self.reason = None
        self.current = None
        self.signature = None
        self.layer_meta = None

    def reject(self, reason):
        if not self.reason:
            self.reason = reason

    def start(self, pages, table, digest):
        blocks = _snapshot(pages, table, self.q.request_id)
        if not blocks or self.table is not None:
            return 'owner'
        ids = self.q.prompt_token_ids
        n = table.num_tokens
        if (type(n) is not int or not 0 < n <= len(ids)
                or len(blocks) != (n + WINDOW-1)//WINDOW):
            return 'length'
        parent = None
        for i, (_, count, key) in enumerate(blocks):
            start = i * WINDOW
            if type(count) is not int or count != min(n-start, WINDOW):
                return 'length'
            parent = digest(parent, ids[start:start+count], model_name=pages.model_name)
            if not isinstance(key, bytes) or key != parent:
                return 'chain'
        self.table, self.blocks = table, blocks
        return None

    def finish(self, pages):
        q = self.q
        if self.reason or not q.cached_tokens:
            return self.reason
        if self.table is None or q.block_table is not self.table:
            return 'owner'
        final = _snapshot(pages, self.table, q.request_id)
        if not final:
            return 'owner'
        # The stock restore walks back over placeholder ends. Nothing may
        # be inserted, skipped or reordered within the retained prefix.
        if len(final) > self.loaded or final != self.blocks[:len(final)]:
            return 'chain'
        n = q.cached_tokens
        if getattr(q, '_exact_applied', False):
            from .exact_replay import endpoint
            if n != len(q.prompt_token_ids)-1 or not q.skip_cache_store:
                return 'length'
            n = endpoint(q)  # validated physical N or N-4, private N-1
        return None if n == sum(b[1] for b in final) else 'length'


def install_chain(s, pending):
    import mlx.core as mx
    from omlx.cache.paged_cache import compute_block_hash
    cache, pages = s.block_aware_cache, s.paged_cache_manager
    tier = s.paged_ssd_cache_manager
    if (cache.paged_cache is not pages or cache.paged_ssd_cache is not tier
            or pages.block_size != WINDOW or pages.model_name != s.config.model_name):
        raise RuntimeError('Unexpected Gemma cache identity')
    restore = cache.reconstruct_cache
    load = tier.load_block_with_metadata
    unpack = tier._reconstruct_cache_data
    strict = getattr(s, '_gemma4_strict_snapshots', False)

    def checked_restore(table, *args, **kwargs):
        proof = getattr(pending, 'proof', None)
        if proof is None:
            return restore(table, *args, **kwargs)
        try:
            reason = proof.start(pages, table, compute_block_hash)
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            reason = 'chain'
        if reason:
            proof.reject(reason)
            return None
        pending.restoring = proof
        try:
            result = restore(table, *args, **kwargs)
            if result is None:
                proof.reject('read')
            return None if proof.reason else result
        finally:
            del pending.restoring

    def checked_load(block_hash, *args, **kwargs):
        proof = getattr(pending, 'restoring', None)
        if proof is None:
            return load(block_hash, *args, **kwargs)
        i = proof.loaded
        if proof.reason or i >= len(proof.blocks) or block_hash != proof.blocks[i][2]:
            proof.reject('chain')
            return None, None
        _, count, key = proof.blocks[i]
        parent = proof.blocks[i-1][2] if i else None
        proof.current = key, parent, count
        proof.signature = None
        proof.layer_meta = None
        try:
            data, meta = load(block_hash, *args, **kwargs)
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            # A malformed RAM entry may fail before it reaches the decoder.
            proof.reject('read')
            return None, None
        finally:
            proof.current = None
        if data is None:
            proof.reject('read')
        elif (proof.signature is None or not isinstance(meta, dict)
                or meta.get('cache_signature') != proof.signature
                or not _index_agrees(meta, proof.layer_meta, strict)
                or meta.get('parent_hash') != parent or meta.get('token_count') != count
                or meta.get('model_name') != pages.model_name or meta.get('num_layers') != 60
                or meta.get('block_size') != WINDOW):
            proof.reject('header')
        if proof.reason:
            return None, None
        proof.loaded += 1
        return data, meta

    def checked_unpack(arrays, file_metadata, num_layers, layer_cache_types=None):
        proof = getattr(pending, 'restoring', None)
        if proof is None or proof.current is None:
            return unpack(arrays, file_metadata, num_layers, layer_cache_types)
        key, parent, count = proof.current
        # This header comes from the RAM/pending entry or the actual file;
        # the metadata returned by load alone can come from the index.
        h = file_metadata
        if (not isinstance(h, dict) or h.get('block_hash') != key.hex()
                or h.get('parent_hash') != (parent.hex() if parent else None)
                or h.get('token_count') != str(count) or h.get('model_name') != pages.model_name
                or h.get('block_size') != str(WINDOW) or h.get('num_layers') != '60'
                or num_layers != 60 or not isinstance(layer_cache_types, (list,tuple))
                or tuple(layer_cache_types) != LAYOUT):
            proof.reject('header')
            return None
        try:
            if (not isinstance(h.get('cache_signature'), str)
                    or json.loads(h.get('layer_cache_types', 'null')) != list(LAYOUT)):
                proof.reject('header')
                return None
            if strict or 'layer_meta_states' in h:
                try:
                    proof.layer_meta = _metadata(json.loads(h.get('layer_meta_states', 'null')))
                except (ValueError, TypeError, RecursionError):
                    proof.reject('header')
                    return None
            data = unpack(arrays, file_metadata, num_layers, layer_cache_types)
            end = proof.loaded*WINDOW+count
            reason = _block_layout(data, count, end, mx.bfloat16)
            if not reason and proof.layer_meta is not None:
                # Sparse local placeholders are not restored. Their metadata
                # can legitimately describe a later snapshot. Real rings must
                # already be canonical before the handler resets the cursor.
                expected = (0, WINDOW, end, min(end, WINDOW))
                for i, row in enumerate(proof.layer_meta):
                    if (i % 6 != 5 and data[i][0].shape != (1,)
                            and not _matches(row, expected)):
                        reason = 'header'
                        break
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            reason = 'buffer'
        if reason:
            proof.reject(reason)
            return None
        proof.signature = h['cache_signature']
        return data

    tier._reconstruct_cache_data = checked_unpack
    tier.load_block_with_metadata = checked_load
    cache.reconstruct_cache = checked_restore

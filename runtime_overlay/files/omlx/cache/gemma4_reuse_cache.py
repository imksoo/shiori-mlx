"""Bounded in-memory Gemma 4 boundary snapshots and confirmed reuse hooks."""

import logging

import mlx.core as mx
import psutil


MODEL = "@GEMMA4_MODEL_NAME@"
GIB = 1024**3
RAM_BYTES = 20 * GIB
SNAPSHOT_LIMIT = 10
LOG = logging.getLogger(__name__)


def capture(scheduler, request_id, snapshot_cache, position, source):
    """Realize an exact snapshot on its inference stream or skip this boundary."""
    request = scheduler.requests.get(request_id)
    if request is None or request.skip_cache_store or len(snapshot_cache) != 60:
        return
    cached = request.cached_tokens or 0
    prompt = request.num_prompt_tokens
    terminal = getattr(request, "generation_prompt_start", 0) or prompt - 1
    block = scheduler.config.paged_cache_block_size
    snapshots = scheduler._boundary_cache_snapshots.setdefault(request_id, {})
    previous_decode = getattr(request, "_reuse_cache_decode", None)
    decode = source in ("decode", "completion")
    if position in snapshots:
        return

    # Retain a small grid across a long new suffix, the final aligned point,
    # and exact tail/junction checkpoints. Keep only the latest decode point.
    stride_blocks = max(1, (terminal - cached + 5 * block - 1) // (5 * block))
    stride = block * (1 << (stride_blocks - 1).bit_length())
    if (source == "prefill" and position % stride and position + block <= terminal
            and position not in (getattr(request, "system_prefix_end", 0),
                                 getattr(request, "junction_end", 0))):
        request._g4_ssd_omitted = getattr(request, "_g4_ssd_omitted", 0) + 1
        return
    current_count = sum(len(entries) for entries in scheduler._boundary_cache_snapshots.values())
    replace_decode = decode and previous_decode in snapshots
    cap = SNAPSHOT_LIMIT if decode or source == "prefill_tail" else SNAPSHOT_LIMIT - 3
    if ((current_count >= cap and not replace_decode)
            or psutil.virtual_memory().available < 16 * GIB
            or scheduler._bypass_hot_cache_under_pressure()):
        LOG.info("gemma4_reuse_cache_v1 staging_skipped=1")
        return

    # Independently sliced global attention data is supplied by the final
    # cache. Keep only local rings, and verify the state aligns to this point.
    rings = [None if i % 6 == 5 else layer for i, layer in enumerate(snapshot_cache)]
    if any(layer is None or getattr(layer, "offset", None) != position
           for i, layer in enumerate(rings) if i % 6 != 5):
        return
    frozen = scheduler._extract_prefill_snapshot_states(rings)
    if not frozen or len(frozen[1]) != 60:
        return
    with mx.stream(scheduler._stream):
        arrays = []
        shape = (1, 16, min(block, position), 256)
        for i, layer in enumerate(frozen[1]):
            state = layer["state"]
            if i % 6 == 5:
                if state:
                    return
                continue
            if len(state) != 2 or any(x.shape != shape or x.dtype != mx.bfloat16 for x in state):
                return
            layer["state"] = tuple(mx.contiguous(x) for x in state)
            arrays.extend(layer["state"])
        mx.eval(arrays)
    if replace_decode:
        del snapshots[previous_decode]
    if decode:
        request._reuse_cache_decode = position
    snapshots[position] = frozen
    scheduler._boundary_snapshot_required = True
    scheduler._enable_mtp_boundary_alignment()
    LOG.info("gemma4_ram_stage_v1 temporary_mib=%d", min(position, block) * 800 // 1024)


def confirm(scheduler, request):
    """Offer only blocks on the validated, actually consumed prefix."""
    manager = scheduler.paged_ssd_cache_manager
    table = request.block_table
    if (not manager or not manager._gemma4_reuse_only or not table
            or not request.cached_tokens or request.skip_cache_store):
        return
    blocks = scheduler.paged_cache_manager.allocated_blocks
    chain = []
    remaining = request.cached_tokens
    for block_id in table.block_ids:
        block = blocks.get(block_id)
        if block is None or block.block_hash is None or block.token_count > remaining:
            break
        chain.append(block.block_hash)
        remaining -= block.token_count
    if chain:
        manager.confirm_gemma4_reuse(chain)

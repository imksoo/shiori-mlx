"""Validate single-request Gemma 4 text prefill before the first model call.

Read only input IDs already held by the scheduler and tensor metadata.
Never evaluate tensors, print content or retain request data in telemetry.
"""
from threading import local
from .layout import validate_layers
from . import MODEL_ID
from .provenance import Proof, install_chain

_MODEL = MODEL_ID


def _text(q):
    return (isinstance(q.prompt_token_ids, list) and bool(q.prompt_token_ids)
            and q.specprefill_indices is None and q.vlm_inputs_embeds is None
            and not q.vlm_extra_keys_for_cache and not q.vlm_cache_key_ranges
            and not q.images and not q.videos)


def _retry_counts(q):
    return (q.memory_requeues, q.prefill_oom_retries,
            getattr(q, 'cache_corruption_retries', 0),
            getattr(q, 'generation_overflow_retries', 0),
            getattr(q, '_kv_retry_serial', 0),
            getattr(q, 'packed_prefill_excluded', False))


def _plain(q):
    return (_text(q) and not any(_retry_counts(q)) and not q.requeued_output_tokens
            and not q.prefill_resumed_tokens and q.requeue_row_state is None)


def _mismatch(q):
    ids, k, layers = q.prompt_token_ids, q.cached_tokens, q.prompt_cache
    # N-1 may be valid. An exact N hit must already have been dropped for
    # Gemma's rotating layers to avoid feeding the final token twice.
    if type(k) is not int or not 0 <= k < len(ids):
        return "length"
    if q.remaining_tokens != (ids[k:] if k else ids):
        return "suffix"
    if not k:
        return None if layers is None and q.block_table is None else "length"
    if (q.block_table is None or q.block_table.num_tokens != k
            or not q.block_table.block_ids or not isinstance(layers, (list, tuple))
            or len(layers) != 60):
        return "length"
    if q.block_table.request_id != q.request_id:
        return "owner"
    return validate_layers(layers, k, replay=getattr(q, "_exact_applied", False))



class Guard:
    def __init__(self):
        self.reset()

    def reset(self):
        self.counts = dict(kv_guard_checked=0, kv_guard_fallbacks=0,
                           kv_guard_length=0, kv_guard_suffix=0,
                           kv_guard_offset=0, kv_guard_buffer=0,
                           kv_guard_owner=0, kv_guard_chain=0, kv_guard_header=0,
                           kv_guard_heads=0, kv_guard_dtype=0, kv_guard_read=0,
                           kv_guard_verified_blocks=0, kv_guard_retry=0)

    def snapshot(self):
        return self.counts.copy()


def install_guard(scheduler):
    """Install once on the dedicated scheduler after backend.start()."""
    guard = Guard()
    manager = scheduler.paged_ssd_cache_manager
    if (scheduler.config.model_name != _MODEL or scheduler.config.max_num_seqs != 1
            or scheduler.config.paged_cache_block_size != 1024
            or not getattr(manager, "_gemma4_reuse_only", False)):
        return guard
    previous = getattr(scheduler, "_gemma4_input_guard", None)
    if previous is not None:
        return previous
    from omlx.patches.mlx_lm_mtp import prompt_priming
    prepare = scheduler._prepare_prefix_cache_for_request
    confirm = manager.confirm_gemma4_reuse
    pending = local()
    install_chain(scheduler, pending)

    def defer(chain):
        # oMLX confirms reuse before returning from its prepare method.
        # Only delay the current thread's promotion until the check succeeds.
        queue = getattr(pending, "queue", None)
        if queue is None:
            return confirm(chain)
        queue.append(chain)

    def cold(request, reason):
        # Release stale prefix state but leave output, sampler and requeue
        # counters intact. The scheduler has already added any emitted IDs
        # to the current prompt exactly once when requeuing under pressure.
        rid = request.request_id
        guard.counts["kv_guard_fallbacks"] += 1
        guard.counts["kv_guard_" + reason] += 1
        scheduler._release_paged_cache_for_request(rid)
        prompt_priming.release_request(scheduler.model, rid)
        drop = getattr(scheduler, "_drop_boundary_snapshots_for_request", None)
        if drop is not None:
            drop(rid)
        else:
            getattr(scheduler, "_boundary_cache_snapshots", {}).pop(rid, None)
        request.block_table = request.prompt_cache = None
        request.cached_tokens = request.shared_prefix_blocks = 0
        request.prefill_resumed_tokens = request.pending_prefix_cache_tokens = 0
        request._prefill_resumed = False
        request.remaining_tokens = request.prompt_token_ids
        request.junction_end = 0
        request._exact_applied = False
        request.skip_cache_store = True
        scheduler._prefix_cache_prepared.add(rid)

    def checked(request):
        if not _text(request):
            return prepare(request)
        prepared = request.request_id in scheduler._prefix_cache_prepared
        counts = _retry_counts(request)
        # A retry can discard the admission mark (OOM / pressure) or keep
        # it (corruption / overflow). Never reacquire the suspect prefix.
        # Ordinary admission deferral during a live prefill is not a retry.
        if (any(counts) or request.requeued_output_tokens or request.requeue_row_state is not None
                or (not prepared and request.prefill_resumed_tokens)):
            if not prepared or getattr(request, "_kv_cold_retry", None) != counts:
                cold(request, "retry")
                folded = request.requeued_output_tokens
                emitted = getattr(request, "output_token_ids", [])
                if (folded != len(emitted) or (folded and (
                        len(request.prompt_token_ids) != request.num_prompt_tokens + folded
                        or request.prompt_token_ids[-folded:] != emitted
                        or not isinstance(request.requeue_row_state, tuple)
                        or len(request.requeue_row_state) != 3))):
                    raise RuntimeError("Gemma retry output state mismatch")
                request._kv_cold_retry = counts
            return
        if prepared:
            return prepare(request)
        pending.proof = proof = Proof(request)
        pending.queue = queue = []
        try:
            result = prepare(request)
        finally:
            del pending.queue, pending.proof
        reason = proof.reason
        if _plain(request):
            guard.counts["kv_guard_checked"] += 1
            try:
                reason = reason or _mismatch(request) or proof.finish(scheduler.paged_cache_manager)
            except (AttributeError, KeyError, TypeError, ValueError, IndexError):
                reason = "buffer"
            if reason is None and request.cached_tokens:
                guard.counts["kv_guard_verified_blocks"] += len(request.block_table.block_ids)
        if reason is None:
            for chain in queue:
                confirm(chain)
            return result
        # No forward has run. Return the acquired refs and discard any
        # position-dependent priming, but keep the scheduler's prepared mark:
        # an admission deferral must not look up the rejected state again.
        cold(request, reason)
        return result

    manager.confirm_gemma4_reuse = defer
    scheduler._prepare_prefix_cache_for_request = checked
    scheduler._gemma4_input_guard = guard
    return guard

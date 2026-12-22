"""Keep the stable assistant turn header in the Gemma 4 KV snapshot."""

HEADER = "<|turn>model\n"
SUFFIX = HEADER + "<|channel>thought\n<channel|>"


def install_turn_boundary(scheduler):
    resolve = scheduler._resolve_generation_prompt_start

    def locate(request):
        resolve(request)
        start = getattr(request, "generation_prompt_start", 0)
        if (not start or getattr(request, "generation_prompt_persists", False)
                or request.generation_prompt_text != SUFFIX):
            return
        # The original resolver has verified the complete suffix. Do not
        # advance across a fused token, an unknown template or an incomplete tail.
        try:
            header = list(scheduler.tokenizer.encode(HEADER, add_special_tokens=False))
        except (TypeError, ValueError, AttributeError):
            return
        ids = request.prompt_token_ids
        if (len(header) == 3 and len(ids) - start == 7
                and list(ids[start:start + 3]) == header):
            request.generation_prompt_start = start + 3

    scheduler._resolve_generation_prompt_start = locate


def install_final_input(scheduler):
    """Capture the final prefill token after MTP has consumed it, before decode."""
    route = scheduler._route_to_vlm_mtp

    def start(request, *args, **kwargs):
        uid = route(request, *args, **kwargs)
        if uid is None or request.generation_prompt_start or request.skip_cache_store:
            return uid
        state = scheduler._vlm_mtp_active[uid]
        n = request.num_prompt_tokens
        cache = state.prompt_cache
        if (state.request is not request or n <= 1 or len(cache) != 60
                or request.requeued_output_tokens or request.memory_requeues
                or request.prefill_oom_retries or request.specprefill_indices is not None
                or request.vlm_extra_keys_for_cache or request.vlm_inputs_embeds is not None
                or not scheduler.paged_ssd_cache_manager._gemma4_reuse_only
                or any(getattr(layer, "offset", None) != n for layer in cache)):
            return uid
        snaps = scheduler._boundary_cache_snapshots.get(request.request_id, {})
        # In stable mode the stop before a tool terminator depends on
        # lookahead, so only the position after it is eligible for reuse.
        if n in snaps or (n - 1 not in snaps and not getattr(request, "_stable_tool", False)):
            return uid
        # Use the existing RAM-only capture, with its shape checks and pressure
        # guard. Keep the old checkpoint if it declines. Aligned and shared
        # snapshots are also used by shorter branches and must stay available.
        scheduler._on_prefill_boundary_snapshot(
            request.request_id, [None if i % 6 == 5 else c for i, c in enumerate(cache)],
            n, source="prefill_tail")
        if (n in snaps and (n-1) % scheduler.config.paged_cache_block_size
                and n-1 not in (request.system_prefix_end, request.junction_end)):
            snaps.pop(n-1, None)
        return uid

    scheduler._route_to_vlm_mtp = start


def keep_branch_point(cache):
    """Allow one more previous turn for a two-turn rollback, within the LRU."""
    discard = cache._discard_tail_block
    pending = None

    def defer(block_hash, layer_cache_types=None):
        nonlocal pending
        prior = pending
        pending = (block_hash, layer_cache_types)
        if prior is not None and prior[0] != block_hash:
            # A revisited tail can be the parent of a new live branch.
            old = prior[0]
            if (old in cache._tail_hashes and old not in cache._tip_lineage
                    and old not in cache._tip_lineage.values()):
                discard(*prior)
        return False

    cache._discard_tail_block = defer

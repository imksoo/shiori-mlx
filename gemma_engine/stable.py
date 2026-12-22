"""Use the same Gemma text prefill boundaries on a cold or resumed request.

A snapshot may only be published at a prefix-determined boundary. This is
specific to the pinned 1024-token grid and must use its own KV namespace.
"""
from bisect import bisect_right

from .strict_snapshot import install_snapshot_checks
from .turn_boundary import HEADER


def stops(ids, header, tool_end):
    # The tool terminator is a singleton in the MTP kickoff. Mirror that
    # shape even when the tool response occurs inside a later prompt.
    result = []
    for i, token in enumerate(ids):
        if token == header[0] and ids[i:i + len(header)] == header:
            result.append(i + len(header))
        elif token == tool_end:
            result.extend((i, i + 1))
    return tuple(result)


def install_stable(s):
    if s.config.max_num_seqs != 1 or s.config.paged_cache_block_size != 1024:
        raise RuntimeError("Unexpected Gemma scheduler configuration")
    header = list(s.tokenizer.encode(HEADER, add_special_tokens=False))
    tool, = s.tokenizer.encode('<tool_response|>', add_special_tokens=False)
    if len(header) != 3 or tool in header:
        raise RuntimeError("Unexpected Gemma template")
    adaptive = s._adaptive_chunk_size
    resolve = s._resolve_generation_prompt_start
    original_capture = s._on_prefill_boundary_snapshot

    def locate(q):
        resolve(q)
        ids = q.prompt_token_ids
        q._stable_stops = stops(ids, header, tool)
        q._stable_tool = bool(ids and ids[-1] == tool)
        if q.generation_prompt_start not in q._stable_stops:
            q.generation_prompt_start = 0

    def size(requested, *, request_id, loop_label, kv_len=0, **kw):
        request = s.requests.get(request_id)
        points = getattr(request, '_stable_stops', ())
        ix = bisect_right(points, kv_len)
        if ix < len(points):
            requested = min(requested, points[ix] - kv_len)
        # Let the safety controller shorten work, but never publish those
        # request-dependent chunks as reusable state.
        n = adaptive(requested, request_id=request_id, loop_label=loop_label,
                     kv_len=kv_len, **kw)
        if n != requested and request is not None and not kw.get('probe'):
            request.skip_cache_store = True
        return n

    def capture(request_id, snapshot_cache, token_count, *, source="prefill", **kw):
        q = s.requests.get(request_id)
        if not q or q.skip_cache_store or source not in ('prefill', 'prefill_tail'):
            return
        n = q.num_prompt_tokens
        tool_tip = token_count == n and getattr(q, '_stable_tool', False)
        if token_count >= n and not tool_tip:
            return
        # The point just before a tool terminator depends on lookahead.
        # Publish only the point after it, the header, or full blocks.
        if token_count % 1024 and token_count != q.generation_prompt_start and not tool_tip:
            return
        return original_capture(request_id, snapshot_cache, token_count, source=source, **kw)

    s._resolve_generation_prompt_start = locate
    s._resolve_system_prefix_end = lambda request: None
    s._resolve_junction_end = lambda request: None
    s._adaptive_chunk_size = size
    s._on_prefill_boundary_snapshot = capture
    install_snapshot_checks(s)
    # The pinned decode path can otherwise write bypassing the prefill hook.
    s._maybe_capture_boundary_snapshot = lambda *args, **kwargs: None

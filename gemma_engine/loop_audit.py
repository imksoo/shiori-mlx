"""Terminal-only diagnostics on committed IDs. No payload or signature leaves this module."""
from contextlib import aclosing
from time import perf_counter
import numpy as np

_LIMIT = 65536


def _threshold(period):
    # Preserve the old evidence thresholds for a like-for-like coverage comparison.
    if period == 1:
        return 128
    if period <= 8:
        return 192
    if period <= 32:
        return 256
    return max(384, 4 * period)


def _support(p):
    # A short run is evidence, not a command to stop the user or change sampling.
    if p == 1:
        return 12
    if p <= 8:
        return max(24, 6 * p)
    if p < 96:
        return max(48, 3 * p)
    return 2 * p


def _offsets(ids):
    """Exact 4-gram offsets, local to one answer. Equal shingles only, no decoding."""
    prev = {}
    offsets = np.zeros(len(ids)-3, dtype=np.int32)
    for i in range(len(offsets)):
        chunk = tuple(ids[i:i+4])
        old = prev.get(chunk)
        if old is not None:
            offsets[i] = i - old
        prev[chunk] = i
    return offsets


def _near(offsets, out):
    # Look for many distinct pieces recurring at nearly the same distance.
    # The displacement may drift with insertions/deletions. Reject low-diversity
    # periodic noise and report only a window with evidence of an actual edit.
    best = None
    for w in (48, 112):
        width = w-3
        if len(offsets) < w + width:
            continue
        starts = np.arange(w, len(offsets)-width+1, w//3)
        if starts[-1] != len(offsets)-width:
            starts = np.append(starts, len(offsets)-width)
        blocks = np.lib.stride_tricks.sliding_window_view(offsets, width)[starts]
        good = (blocks >= w)
        eligible = np.flatnonzero(good.sum(axis=1) * 100 >= width * 65)
        if not len(eligible):
            continue
        a = blocks[eligible]
        # Median of positive distances. Avoid quadratic candidate comparisons.
        sorted_a = np.sort(np.where(a>=w, a, 0),axis=1)
        mid = sorted_a[np.arange(len(a)), width - 1 - (a>=w).sum(axis=1)//2]
        close = (a>=w) & (np.abs(a-mid[:,None]) <= np.minimum(32, np.maximum(4,mid//10))[:,None])
        support = close.sum(axis=1)
        hits = np.flatnonzero((support*100 >= 65*width) & (support < width))
        # A bounded subset of high-scoring windows, with preference for later positions.
        if len(hits)>32:
            hits=hits[np.argsort(support[hits],kind='stable')[-32:]]
        for j in hits:
            at = int(starts[eligible[j]])
            lag = int(mid[j])
            if at < lag:
                continue
            matched = np.flatnonzero(close[j])
            prior = at + matched - a[j,matched]
            if (np.count_nonzero(np.diff(prior)>0) < len(prior)*.9
                    or matched[0] > width//4 or matched[-1] < width*3//4):
                continue
            score = int(support[j])*10000//width
            key = (w,score,at)
            if best is None or key > best:
                best = key
                out.update(loop_similar=1,loop_sim_at=at+1,loop_sim_lag=lag,
                           loop_sim_window=w,loop_sim_coverage_bp=score)


def token_counts(ids, markers=None):
    """1-based positions. Full survey for 1..256, bounded candidate search beyond."""
    n=len(ids)
    if n>_LIMIT:
        return dict(loop_limited=1)
    out = dict(loop_checked=1,loop_checked_n=n,loop_exact=0,loop_period=0,loop_span=0,
               loop_cycles=0,loop_at=0,loop_end=0,loop_legacy_strength=0,loop_similar=0,
               loop_in_tool=0,loop_tool_opens=0,loop_tool_closes=0,loop_tool_last_at=0)
    a=np.asarray(ids,dtype=np.int64)
    if a.ndim!=1:
        raise ValueError('shape')
    if markers is not None:
        begin,end=markers
        opens=np.flatnonzero(a==begin)
        closes=np.flatnonzero(a==end)
        out.update(loop_tool_opens=len(opens),loop_tool_closes=len(closes),
                   loop_tool_last_at=int(opens[-1])+1 if len(opens) else 0)
        if len(opens) and (not len(closes) or opens[-1]>closes[-1]):
            out['loop_tool_open_tokens']=n-int(opens[-1])
    if n<12:
        return out
    periods=list(range(1,min(256,n//2)+1))
    if n>=96:
        offsets=_offsets(ids)
        if n>=514:
            freq=np.bincount(offsets,minlength=n)
            freq[:257]=0
            freq[n//2+1:]=0
            choices=np.flatnonzero(freq>=8)
            if len(choices)>32:
                choices=choices[np.argsort(freq[choices],kind='stable')[-32:]]
            periods.extend(sorted(map(int,choices)))
        _near(offsets,out)
    # Search all positions; sampling the tail can miss a loop between two samples.
    for p in periods:
        minimum=_support(p)
        if n<minimum:
            continue
        eq=a[:-p]==a[p:]
        if np.count_nonzero(eq)<minimum-p:
            continue
        edges=np.flatnonzero(np.diff(eq,prepend=False,append=False))
        lengths=edges[1::2]-edges[::2]
        j=int(np.argmax(lengths))
        span=int(lengths[j])+p
        if span<minimum:
            continue
        if p<=256 and span>=_threshold(p):
            out['loop_legacy_strength']=1
        if span>out['loop_span']:
            start=int(edges[2*j])
            out.update(loop_exact=1,loop_period=p,loop_span=span,loop_cycles=span//p,
                       loop_at=start+1,loop_end=start+span)
        if span==n and (out['loop_legacy_strength'] or p>256):
            break
    if out['loop_exact'] and markers is not None:
        k=out['loop_at']-1
        before=opens[opens<=k]
        out['loop_in_tool']=int(bool(len(before)) and not np.any((closes>before[-1]) & (closes<=k)))
    return out


class TerminalObserver:
    """One local server instance, one admitted request. Keep no reference to output."""
    def __init__(self, engine, tokenizer):
        self.sink = None
        self.markers = None
        try:
            opening, = tokenizer.encode('<|tool_call>',add_special_tokens=False)
            closing, = tokenizer.encode('<tool_call|>',add_special_tokens=False)
            if opening != closing:
                self.markers = (opening,closing)
        except Exception:
            pass
        original = engine.stream_outputs

        async def observed(*args, **kwargs):
            sink = self.sink
            async with aclosing(original(*args,**kwargs)) as stream:
                async for item in stream:
                    if item.finished and sink is not None and sink is self.sink:
                        try:
                            start=perf_counter()
                            ids=item.output_token_ids
                            if not isinstance(ids,(list,tuple)) or len(ids)!=item.completion_tokens:
                                sink['loop_id_mismatch']=1
                            else:
                                sink.update(token_counts(ids,self.markers))
                                sink['loop_marker_check']=int(self.markers is not None)
                            sink['loop_scan_us']=int(1e6*(perf_counter()-start))
                        except Exception:
                            sink['loop_error']=1
                    yield item
        self._original, self._hook = original, observed
        engine.stream_outputs = observed

    def detach(self, engine):
        self.sink = None
        if getattr(engine, 'stream_outputs', None) is self._hook:
            engine.stream_outputs = self._original
        self._hook = self._original = None


def finish_counts(row):
    """Combine numeric facts after the normal parser and all stream flushes."""
    at_cap = int(row.get('output_tokens',0) >= row.get('output_budget_tokens',0) > 0)
    cut = int(bool(row.get('gen_end_length') or at_cap))
    open_tail = int(bool(row.get('env_open_at') and not row.get('env_limited')))
    # Attribute only a marker-correlated tail. A repeated passage may be
    # intentional, so report overlap and never infer a cause or a failed write.
    token_start = row.get('loop_tool_last_at',0)
    aligned = bool(open_tail and token_start and row.get('loop_tool_open_tokens')
                   and row.get('env_starts') == row.get('loop_tool_opens'))
    window = row.get('loop_sim_at',0)
    before = window - row.get('loop_sim_lag',0)
    inside_exact = bool(window and row.get('loop_exact') and before >= row.get('loop_at',1)
                        and window+row.get('loop_sim_window',0)-1 <= row.get('loop_end',0))
    from .group_audit import merge_groups
    try:
        merge_groups(row)
    except Exception:
        row['group_merge_error'] = 1
    row.update(loop_version=4, gen_at_cap=at_cap, env_token_aligned=int(aligned),
               char_without_id_exact=int(bool(row.get('char_exact') and row.get('loop_checked')
                                              and not row.get('loop_exact'))),
               env_open_char_exact=int(bool(open_tail and not row.get('para_native')
                                            and row.get('char_exact')
                                            and row.get('char_at',0) >= row['env_open_at'])),
               env_open_exact=int(aligned and row.get('loop_at',0)>=token_start),
               env_open_window=int(aligned and before>=token_start and not inside_exact),
               loop_sim_in_exact=int(inside_exact),
               gen_context_bound=int(row.get('requested_output_tokens',0)>row.get('output_budget_tokens',0)>0),
               loop_prior_missed=int(bool(row.get('loop_legacy_strength') and not row.get('repetition_events'))),
               env_cut_open=int(bool(cut and open_tail)),
               env_cut_partial=int(bool(cut and row.get('env_partial_open'))),
               env_closed_no_call=int(bool(row.get('env_complete') and row.get('tool_parse_completed')
                                            and not row.get('tool_calls_parsed'))),
               env_open_para_repeat=int(bool(open_tail and row.get('para_repeat',0)+1 >= row['env_open_at']
                                             and row.get('para_chars') and not row.get('para_native'))))

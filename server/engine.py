"""Offline candidate. Match mlx_lm.generate_step's final prompt token boundary."""
from dataclasses import dataclass
from threading import current_thread
import mlx.core as mx
from mlx_vlm.models.cache import KVCache, RotatingKVCache
from mlx_vlm.speculative.mtp import _mtp_rounds

STEP = 1024


@dataclass(frozen=True, repr=False)
class _Checkpoint:
    prefix: tuple
    layers: tuple
    size: int


@dataclass(frozen=True, repr=False)
class Result:
    tokens: tuple
    restored: int
    forwarded: int
    retained_bytes: int
    fallback: bool
    utf8_resampled: int = 0
    utf8_discarded: int = 0
    utf8_replayed: int = 0
    mtp_rounds: int = 0
    mtp_wide: int = 0
    mtp_drafted: int = 0
    mtp_accepted: int = 0
    gqa_fast: int = 0
    gqa_fallback: int = 0
    mtp_projected: int = 0
    mtp_projected_rows: int = 0
    mtp_used_rows: int = 0
    branch_tokens: int = 0
    disk_tokens: int = 0


def _check(cache, position):
    if len(cache) != 60:
        raise ValueError("layer count")
    for i, layer in enumerate(cache):
        local = i % 6 != 5
        if type(layer) is not (RotatingKVCache if local else KVCache):
            raise ValueError("layout")
        if layer.offset != position:
            raise ValueError("offset")
        if local and (layer.max_size != STEP or layer.keep != 0):
            raise ValueError("window")
        if position:
            k, v = layer.keys, layer.values
            need = min(position, STEP) if local else position
            if (k.shape != v.shape or k.ndim != 4 or k.shape[0] != 1
                    or k.shape[2] < need or k.dtype != v.dtype
                    or (local and not 0 <= layer._idx <= k.shape[2])):
                raise ValueError("invalid KV")


def _block_shape(rows, cursor, length, local):
    # These snapshots are always taken after a complete 1024-token concat.
    # An in-range cursor is insufficient: it can describe a different rotation.
    want = min(length, 2 * STEP - 1) if local else length
    if (not length or length % STEP or rows != want or
            (local and (type(cursor) is not int or cursor != want)) or
            (not local and cursor is not None)):
        raise ValueError("checkpoint position")


def _freeze(cache, prefix, budget):
    _check(cache, len(prefix))
    for i, layer in enumerate(cache):
        _block_shape(layer.keys.shape[2], getattr(layer,'_idx',None), len(prefix), i%6 != 5)
    size = sum(c.keys.nbytes + c.values.nbytes for c in cache)
    if size > budget:
        return None
    # Only this private object owns these handles. Never feed them to the model.
    layers = tuple((mx.array(c.keys), mx.array(c.values), getattr(c, '_idx', None))
                   for c in cache)
    mx.eval(*[a for k, v, _ in layers for a in (k, v)])
    return _Checkpoint(prefix, layers, size)


def _restore(model, snap):
    cache = model.make_cache()
    for i, (c, (k, v, index)) in enumerate(zip(cache, snap.layers, strict=True)):
        _block_shape(k.shape[2], index, len(snap.prefix), i%6 != 5)
        c.keys, c.values = mx.array(k), mx.array(v)
        c.offset = len(snap.prefix)
        if index is not None:
            c._idx = index
    _check(cache, len(snap.prefix))
    return cache


def _shared_block(ids, edge, start, snaps):
    """Choose one measured common ancestor, never infer equality from length."""
    best = start
    for snap in snaps:
        if snap is None:
            continue
        stop = min(edge, len(snap.prefix))
        if stop <= best or snap.prefix[:best] != ids[:best]:
            continue
        pos = best
        while pos < stop and ids[pos:pos+STEP] == snap.prefix[pos:pos+STEP]:
            pos += STEP
        if pos == edge:
            return 0
        best = max(best, pos)
    return best if best > start else 0


def _tail_bytes(cache, pos, edge):
    # Account for both the future full layers and the largest retained window.
    return sum((c.keys.nbytes + c.values.nbytes) // c.keys.shape[2] *
               (edge if i % 6 == 5 else min(edge, 2 * STEP - 1))
               for i, c in enumerate(cache))


def _prompt_end(model, cache, ids, pos, safe):
    # pos is the final full cache block before the last prompt token.
    # Exclude the final token from prefill, even at an exact multiple of STEP.
    _check(cache, pos)
    final = len(ids) - 1
    if not 0 <= final - pos < STEP:
        raise ValueError("bad prefill boundary")
    if pos < final:
        safe()
        partial = model(mx.array([ids[pos:final]]), cache=cache, logits_to_keep=1)
        mx.eval(partial.logits)
        _check(cache, final)
    safe()
    last = model(mx.array([ids[final:]]), cache=cache, return_hidden=True,
                 return_shared_kv=True, logits_to_keep=1)
    mx.eval(last.logits)
    _check(cache, len(ids))
    return last


class Engine:
    def __init__(self, model, drafter=None, *, budget=0, context=65536, archive=None, multi=False,
                 mtp_width=4, draft_gqa=False, project_mtp=False):
        if type(mtp_width) is not int or mtp_width not in (4, 16) or type(draft_gqa) is not bool:
            raise ValueError("unsupported assistant options")
        if type(project_mtp) is not bool:
            raise ValueError("unsupported verification option")
        self.project_mtp = project_mtp
        self.mtp_width, self.draft_gqa = mtp_width, draft_gqa
        self.archive = archive
        self.multi = multi
        self._recent = ()
        self._owner = current_thread()
        self._model, self._draft = model, drafter
        self._saved = None
        self._busy = False
        self.budget, self.context = budget, context

    def _publish(self, snap, priority=()):
        # Only committed snapshots are reachable. No block-number maps.
        keep=[]
        available=self.budget-snap.size
        if self.multi:
            retained = {snap.prefix}
            for prev in (*priority, self._saved, *self._recent):
                if prev is None or prev.size > available or prev.prefix in retained:
                    continue
                keep.append(prev)
                retained.add(prev.prefix)
                available -= prev.size
        self._saved=snap
        self._recent=tuple(keep)

    def generate(self, ids, *, limit=12, reuse=True, inspect=None, stop_ids=(), temperature=0.0, top_p=0.95, on_token=None, check=None, seed=None, top_k=0, min_p=0, penalties=None, batch=None):
        if current_thread() is not self._owner or self._busy:
            raise RuntimeError("single owner required")
        ids = tuple(ids)
        if not ids or limit < 1 or len(ids) + limit > self.context:
            raise ValueError("context")
        if any(type(t) is not int or not 0 <= t < self._model.config.vocab_size for t in ids):
            raise ValueError("token")
        if not (0 <= temperature <= 2 and 0 < top_p <= 1):
            raise ValueError("sampling")
        self._busy = True
        try:
            return self._run(ids, limit, reuse, inspect, stop_ids, temperature, top_p, on_token, check, seed, top_k, min_p, penalties, batch)
        finally:
            self._busy = False

    def _run(self, ids, limit, reuse, inspect, stop_ids, temperature, top_p, on_token, check, seed, top_k, min_p, penalties, batch):
        from mlx_lm.sample_utils import make_sampler
        from tool_protocol import AFTER
        import text_stream
        if seed is not None: mx.random.seed(seed)
        sampler=make_sampler(temp=temperature,top_p=top_p,top_k=top_k,min_p=min_p)
        processors=[]
        ngram=0
        if penalties:
            from mlx_lm.sample_utils import make_logits_processors
            params=dict(penalties)
            ngram=params.pop('no_repeat_ngram_size',0)
            window=params.pop('ngram_window',0) or 0
            processors=make_logits_processors(**params)
        history=list(ids) if processors or ngram else None
        def constrain(proposed, get_logits):
            # Restrict only new predictions, never splice or trim a tool batch.
            # Preserve nucleus/min-p/top-k settings over the legal vocabulary.
            def scores():
                nonlocal legal
                logits = get_logits().astype(mx.float32)
                logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                legal = logp[:, mx.array(AFTER)]
                return legal[0].tolist()
            def draw():
                sub = make_sampler(temp=temperature, top_p=top_p, min_p=min_p,
                                   top_k=top_k if top_k < len(AFTER) else 0)
                lp = legal - mx.logsumexp(legal, axis=-1, keepdims=True)
                return AFTER[int(sub(lp).item())]
            legal = None
            return batch.select(proposed, scores, draw)
        def pick(y, *, scalar_retry=False):
            logits=y.logits[:,-1,:]
            if processors:
                prior=mx.array(history)
                for process in processors:
                    logits=process(prior,logits)
            if ngram and len(history)>=ngram:
                span=history[-window:] if window else history
                suffix=tuple(span[-(ngram-1):]) if ngram>1 else ()
                banned={span[j] for j in range(ngram-1,len(span))
                        if tuple(span[j-ngram+1:j])==suffix}
                if banned:
                    if len(banned)>=logits.shape[-1]:raise ValueError('no valid next token')
                    logits[:,mx.array(sorted(banned))]=-mx.inf
            if scalar_retry:
                # Draw once from the target at the SAME position. No special
                # protocol ID, incomplete byte prefix, or standalone continuation
                # may become a substitute for an invalid scalar. Require the
                # same support floor as the existing boundary resampler.
                import math
                logits=logits.astype(mx.float32)
                total=float(mx.logsumexp(logits,axis=-1).item())
                logits[:,:107]=-mx.inf
                logits[:,text_stream.BYTE_BASE+128:text_stream.BYTE_END]=-mx.inf
                legal=float(mx.logsumexp(logits,axis=-1).item())
                if not math.isfinite(legal-total) or legal-total < math.log(.05):
                    raise text_stream.DecodeRejected('unsupported_scalar')
            picked=int(sampler(logits-mx.logsumexp(logits,axis=-1,keepdims=True)).item())
            if scalar_retry and (picked<107 or
                    text_stream.BYTE_BASE+128<=picked<text_stream.BYTE_END or
                    not math.isfinite(float(logits[0,picked].item()))):
                raise text_stream.DecodeRejected('invalid_scalar_draw')
            if batch and batch.between:
                picked = constrain(picked, lambda: logits)
            if history is not None:history.append(picked)
            return picked
        model = self._model
        guard = getattr(self, 'guard', lambda: True)
        def safe():
            if check: check()
            return guard()
        if not safe():
            self._saved = None
            self._recent = ()
        # Identical chunk boundaries on cache hits and cold runs.
        edge = (len(ids)-1)//STEP*STEP
        start = 0
        fallback = False
        cache = model.make_cache()
        old = None
        if reuse:
            for snap in (self._saved,*self._recent):
                if (snap is not None and len(snap.prefix)<=edge and snap.size<=self.budget
                        and (old is None or len(snap.prefix)>len(old.prefix))
                        and snap.prefix==ids[:len(snap.prefix)]):
                    old=snap
            del snap
        disk = None
        # A short RAM prefix must not hide a longer, verified SSD hit.
        # Never load a duplicate when the RAM prefix is just as good.
        floor = len(old.prefix) if old else 0
        if reuse and self.archive and edge > floor and self.budget and safe():
            try:
                disk = self.archive.longest(ids, edge, self.budget, after=floor)
                if disk:
                    old = disk
            except Exception:
                self.archive.errors += 1
                fallback = True
        if old and old.size <= self.budget and len(old.prefix) <= edge and ids[:len(old.prefix)] == old.prefix:
            try:
                cache = _restore(model, old)
                start = len(old.prefix)
            except (ValueError, AttributeError, TypeError):
                self._saved = None
                self._recent = ()
                old = None
                fallback = True
        pos = start
        pending = anchor = None
        branch = (_shared_block(ids, edge, start, (self._saved, *self._recent))
                  if self.multi and reuse and start < edge and self.budget else 0)
        while pos < edge:
            safe()
            _check(cache, pos)
            y = model(mx.array([ids[pos:pos+STEP]]), cache=cache, logits_to_keep=1)
            mx.eval(y.logits)
            pos += STEP
            _check(cache, pos)
            if pos == branch and safe():
                room = self.budget - _tail_bytes(cache, pos, edge)
                if room > 0:
                    anchor = _freeze(cache, ids[:pos], room)
        if reuse and edge > start and self.budget and safe():
            pending = _freeze(cache, ids[:edge], self.budget)
        y = _prompt_end(model, cache, ids, pos, safe)
        if inspect:
            inspect(cache, y.logits)
        scalar=text_stream.ScalarBuffer()
        discarded=replayed=0
        out=[]
        def accept(token):
            safe()
            out.append(token)
            n=scalar.push(token,len(out)==limit)
            if n<0:
                return True
            if n:
                for index in range(len(out)-n,len(out)):
                    committed=out[index]
                    if batch:
                        batch.commit(committed)
                    if on_token and committed not in stop_ids and on_token(committed):
                        del out[index+1:]
                        return True
            return token in stop_ids or len(out)==limit

        stats = dict(fast=0, fallback=0, projected=0, rows=0, used=0)
        drafts = accepted = ()
        rejected=None
        stopped=accept(pick(y))
        if not stopped:
            if self._draft is None or history is not None:
                while True:
                    y=model(mx.array([[out[-1]]]), cache=cache, logits_to_keep=1)
                    if accept(pick(y)):break
            else:
                run_rounds = _mtp_rounds
                if self.project_mtp and temperature > 0:
                    from mtp_options import projected
                    run_rounds = projected(run_rounds, stats)
                rounds = run_rounds(model, self._draft, cache, y.hidden_states[-1],
                    y.shared_kv_states, first_bonus=out[0], max_tokens=limit,
                    sampler=sampler, draft_block_size=self.mtp_width,
                    greedy_sampling=temperature==0)
                if self.draft_gqa:
                    from mtp_options import optimized
                    rounds = optimized(rounds, self._draft, stats)
                try:
                    for tok, _ in rounds:
                        if batch and batch.between and not batch.accepts(int(tok)):
                            rejected = int(tok)
                            break
                        if accept(int(tok)):break
                finally:
                    rounds.close()
                    del rounds
                drafts = getattr(self._draft, "draft_lens", ())
                accepted = getattr(self._draft, "accept_lens", ())
        while rejected is not None or scalar.pending:
            if scalar.pending:
                # Never edit an emitted token. Reject only the unfinished
                # speculative scalar. One replay at most per generation.
                if discarded or rejected is not None:
                    raise text_stream.DecodeRejected('recurrent_invalid_utf8')
                discarded=scalar.pending
                del out[-discarded:]
                scalar.reset()
                if history is not None:
                    del history[-discarded:]
            # An MTP round may already have committed extra tokens. Rebuild
            # the target KV with only the prompt and the accepted prefix.
            del cache, y
            snap = pending or (old if start else None)
            if not safe():
                raise MemoryError('no headroom for boundary replay')
            cache = _restore(model, snap) if snap else model.make_cache()
            origin = len(snap.prefix) if snap else 0
            for pos in range(origin, edge, STEP):
                safe()
                _check(cache, pos)
                y = model(mx.array([ids[pos:pos+STEP]]), cache=cache,
                          logits_to_keep=1)
                mx.eval(y.logits)
            y = _prompt_end(model, cache, ids, edge, safe)
            for j in range(0, len(out), STEP):
                safe()
                _check(cache, len(ids)+j)
                y = model(mx.array([out[j:j+STEP]]), cache=cache, logits_to_keep=1)
                mx.eval(y.logits)
            _check(cache, len(ids)+len(out))
            if rejected is not None:
                batch.replayed += len(ids)+len(out)-origin
                next_id=constrain(rejected,lambda:y.logits[:, -1, :])
                rejected=None
            else:
                replayed=len(ids)+len(out)-origin
                next_id=pick(y,scalar_retry=True)
            while not accept(next_id):
                y=model(mx.array([[out[-1]]]), cache=cache, logits_to_keep=1)
                next_id=pick(y)
        # An internal retry is still one client request. Do not let it turn
        # a one-use prompt into evidence of reuse for SSD persistence.
        if batch is None and start and self.archive and disk is None and safe():
            try:
                self.archive.publish(old)
            except Exception:
                self.archive.errors += 1
        if start and pending is None and safe():
            self._publish(old)
        kept_branch = 0
        if pending is not None and safe():
            self._publish(pending, (anchor, old if start else None))
            if anchor is not None and any(s is anchor for s in self._recent):
                kept_branch = len(anchor.prefix)
        return Result(tuple(out), start, len(ids)-start,
                      (self._saved.size if self._saved else 0)+sum(s.size for s in self._recent), fallback,
                      int(discarded>0),discarded,replayed,
                      len(drafts), sum(n > 3 for n in drafts), sum(drafts), sum(accepted),
                      stats['fast'], stats['fallback'],
                      stats['projected'], stats['rows'], stats['used'],
                      kept_branch, start if disk is not None else 0)

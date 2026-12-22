"""Passive observation for one local model. No decode, I/O or stop decisions.

One cumulative record per event. Sum terminal records only. Events identify
no request. Compare existing committed output positions in place, and keep no
prompt, token values, sequence copies, text or fingerprints in the observer.
"""
import json

TARGET = '@GEMMA4_MODEL_NAME@'
STRIDE = 16
INTERVAL = 512
MAX_PERIOD = 256


def evidence_length(period):
    if not 1 <= period <= MAX_PERIOD:
        raise ValueError('Unsupported period')
    if period == 1:
        return 128
    if period <= 8:
        return 192
    if period <= 32:
        return 256
    return max(384, 4 * period)


_LIMITS = tuple((p, evidence_length(p)) for p in range(1, MAX_PERIOD + 1))


def detect(values):
    """Exact trailing periodicity only, using the smallest supported period."""
    n = len(values)
    if n < 128:
        return None
    last = values[-1]
    for period, span in _LIMITS:
        if span > n:
            break
        if last != values[n - 1 - period]:
            continue
        for i in range(n - 2, n - span + period - 1, -1):
            if values[i] != values[i - period]:
                break
        else:
            return period, span
    return None


def _counts():
    return dict(rounds=0, drafted=0, accepted=0, first_rejections=0)


class _Observation:
    """Request-local state, with no references to the drafter or token list."""
    __slots__ = ('mtp','route','period','span','at','counts','width','done','invalid')

    def __init__(self, mtp, route):
        self.mtp = int(bool(mtp))
        self.route = ('batch' if not self.mtp else
                      route if type(route) is str and route in ('standard','project','vector') else 'mtp')
        self.period = self.span = self.at = 0
        self.counts = _counts()
        self.width = {}
        self.done = self.invalid = False

    def update(self, drafter):
        """Only read new lengths. At most one request owns the drafter."""
        model = drafter.model
        drafts, accepts = model.draft_lens, model.accept_lens
        if type(drafts) not in (list, tuple) or type(accepts) not in (list, tuple):
            raise ValueError('Bad count history')
        n = len(drafts)
        first = self.counts['rounds']
        if len(accepts) != n or n < first:
            raise ValueError('History length mismatch')
        for i in range(first, n):
            count, hits = drafts[i], accepts[i]
            if type(hits) is float and hits.is_integer():
                hits = int(hits)
            if (type(count) is not int or not 1 <= count <= 255
                    or type(hits) is not int or not 0 <= hits <= count):
                raise ValueError('Invalid counters')
            width = count + 1
            if width not in self.width:
                self.width[width] = _counts()
            for bucket in (self.counts,self.width[width]):
                bucket['rounds'] += 1
                bucket['drafted'] += count
                bucket['accepted'] += hits
                bucket['first_rejections'] += int(hits == 0)
        if (drafts is not model.draft_lens or accepts is not model.accept_lens
                or n != len(drafts) or n != len(accepts)):
            raise ValueError('History changed')

    def report(self, log, event, n, end='none'):
        valid = int(not self.invalid and self.counts['rounds'] > 0)
        obj = dict(event=event, mtp=self.mtp, route=self.route, emitted=n,
                   period=self.period, span=self.span, at=self.at, end=end,
                   valid=valid, by_width=self.width if valid else {},
                   **(self.counts if valid else _counts()))
        log.info('gemma4_observe_v2 %s', json.dumps(obj, separators=(',',':'), allow_nan=False))


def observe(request, before, mtp, drafter, finished, reason, log, *, aborted=False):
    """Sample committed lengths every 16 tokens and also at normal termination.

    First bonus precedes drafter reset; never attribute a prior request's
    counters to a new single-token request. MTP counts include the current
    verified round, which may still be draining at a progress checkpoint.
    """
    n = request.num_output_tokens
    if type(n) is not int or n < 0:
        return
    state = getattr(request, '_g4_observe_v2', None)
    if state is None:
        if aborted:
            return
        state = _Observation(mtp, getattr(request, '_g4_route_v2', None))
        request._g4_observe_v2 = state
        state.report(log, 'start', n)
    if state.done:
        return
    terminal = finished or aborted
    fresh = n > before
    matched = False
    if not state.period and n >= 128 and (terminal or (fresh and n % STRIDE == 0)):
        hit = detect(request.output_token_ids)
        if hit is not None:
            state.period, state.span = hit
            state.at = n
            matched = True
    progress = fresh and n > 0 and n % INTERVAL == 0 and not terminal
    if not (matched or progress or terminal):
        return
    if state.mtp and n >= 2 and not state.invalid:
        try:
            state.update(drafter)
        except Exception:
            state.invalid = True
    if matched:
        state.report(log, 'period', n)
    if terminal:
        state.done = True
        end = ('abort' if aborted else reason if type(reason) is str and
               reason in ('length','stop') else 'other')
        state.report(log, 'abort' if aborted else 'finish', n, end)
    elif progress:
        state.report(log, 'progress', n)

"""Passive comparison of disjoint passages within one generated reply.

No input context, decoder state, I/O, logging or cross-request storage. Counts
are observations, not a decision to suppress output or retry a tool.
"""
from collections import deque
import re

# End offsets exclude the separator. Also accept escaped newlines in generated
# JSON arguments and Gemma's string delimiters around a long tool argument.
_BREAK = re.compile(r'[\r\n]+|\\[rn]|<\|"\|>')
_MAX_CHARS = 160_000
_MAX_LINES = 8
_MIN_CHARS = 96
_HISTORY = 16
_BUDGET = 3_200_000


def _lines(s):
    start = 0
    for m in _BREAK.finditer(s):
        if start < m.start():
            yield start, m.start()
        start = m.end()
    if start < len(s):
        yield start, len(s)


def _passages(s):
    # A long line stands alone. Short dialogue lines can form a passage but
    # do not borrow a long following paragraph to pass the length threshold.
    short = deque(maxlen=_MAX_LINES)
    for a, b in _lines(s):
        raw = s[a:b]
        line = raw.strip()
        if not line:
            continue
        a += len(raw) - len(raw.lstrip())
        b = a + len(line)
        if len(line) >= _MIN_CHARS:
            short.clear()
            yield a, b, line
            continue
        short.append((a, line))
        while short and sum(len(v) for _, v in short) >= _MIN_CHARS:
            # A single repeated line belongs to the simple-period detector.
            if any(v != line for _, v in short):
                yield short[0][0], b, ''.join(v for _, v in short)
            short.popleft()


def _halves(body):
    mid = len(body)//2
    return ({body[i:i+3] for i in range(mid-2)},
            {body[i:i+3] for i in range(mid, len(body)-2)})


def _score(left, right):
    # Positional trigram Dice. Both halves must agree to avoid counting a
    # shared heading, quoted opening or footer as a repeated passage.
    overlaps = total = 0
    for a, b in zip(left, right):
        hits = len(a & b)
        denom = len(a) + len(b)
        if hits * 200 < 55 * denom:
            return 0
        overlaps += hits
        total += denom
    score = (20_000 * overlaps) // total
    return score


def _edit_similarity(a, b):
    """Exact Levenshtein similarity in basis points for bounded candidates.

    The bit-vector state is scoped to this pair. Mask off high bits after
    shifting to keep the width bounded by the length of the shorter passage.
    """
    if len(a)>len(b):
        a,b=b,a
    m=len(a)
    if not m:
        return 0 if b else 10000
    chars={}
    for i,c in enumerate(a):
        chars[c]=chars.get(c,0) | (1<<i)
    mask,high=(1<<m)-1,1<<(m-1)
    pos,neg,cost=mask,0,m
    for c in b:
        eq=chars.get(c,0)
        match=(((eq & pos)+pos)^pos) | eq
        plus=neg | ~(match | pos)
        minus=pos & match
        cost+=int(bool(plus & high))-int(bool(minus & high))
        plus=(plus<<1 | 1) & mask
        minus=(minus<<1) & mask
        vertical=eq | neg
        pos=(minus | ~(vertical | plus)) & mask
        neg=plus & vertical
    return (len(b)-cost)*10000//len(b)


def _character_periods(s):
    """All short periods, plus bounded candidates for longer runs of prose."""
    n = len(s)
    yield from range(1, min(256, n // 2) + 1)
    if n < 514:
        return
    # A repeated long passage often has many non-overlapping, identical
    # anchors, including when it contains no newline or sentence separator.
    # Only candidate discovery is sampled. Confirm every character below.
    votes = {}
    for i in range(257, n - 15, 64):
        j = s.rfind(s[i:i+16], max(0, i - 16384), i)
        p = i - j
        if j >= 0 and 256 < p <= n // 2:
            votes[p] = votes.get(p, 0) + 1
    candidates = sorted((p for p in votes if votes[p] >= 2),
                        key=lambda p: (-votes[p], p))
    yield from sorted(candidates[:32])


def _character_counts(s, offset):
    """Check literal Unicode code points, independent of token boundaries.

    One-based inclusive positions in the original text, like env_open_at.
    No normalizing, stripping, retokenization, or modification of the reply.
    """
    import numpy as np
    n = len(s)
    counts = dict(char_checked=1, char_checked_n=n, char_limited=int(offset > 0),
                  char_exact=0, char_at=0, char_end=0, char_period=0,
                  char_span=0, char_cycles=0, char_has_alnum=0)
    if n < 12:
        return counts
    # Fixed-width units keep supplementary characters at a single position.
    codes = np.frombuffer(s.encode("utf-32-le", errors="surrogatepass"), dtype="<u4")
    for p in _character_periods(s):
        if p == 1:
            minimum = 12
        elif p <= 8:
            minimum = max(24, 6*p)
        elif p < 96:
            minimum = max(48, 3*p)
        else:
            minimum = 2*p
        if n < minimum:
            continue
        equal = codes[p:] == codes[:-p]
        needed = max(minimum, counts["char_span"] + 1) - p
        count = np.count_nonzero(equal)
        if count < needed:
            continue
        if count > 1024 and needed >= 16:
            # Bound temporary work for noise from tiny alphabets. A run of
            # 16 matches is necessary here and checked at every offset.
            run = equal
            for gap in (1, 2, 4, 8):
                run = run[:-gap] & run[gap:]
            if not run.any():
                continue
        edges = np.flatnonzero(np.diff(equal, prepend=False, append=False))
        lengths = edges[1::2] - edges[::2]
        j = int(np.argmax(lengths))
        span = int(lengths[j]) + p
        if span >= minimum and span > counts["char_span"]:
            start = int(edges[2*j])
            counts.update(char_at=offset+start+1, char_end=offset+start+span,
                          char_exact=1, char_span=span, char_period=p,
                          char_cycles=span//p,
                          char_has_alnum=int(any(c.isalnum() for c in s[start:start+p])))
            if span == n:
                break
    return counts


def passage_counts(text):
    result = _paragraph_counts(text)
    start = max(0, len(text) - _MAX_CHARS)
    try:
        from .group_audit import group_counts
        result.update(group_counts(text[start:], offset=start))
        result['group_limited'] = int(start > 0)
    except Exception:
        result['group_error'] = 1
    try:
        result.update(_character_counts(text[start:], start))
    except Exception:
        # A failure in this independent diagnostic must preserve the others.
        result["char_error"] = 1
    return result


def _paragraph_counts(text):
    """Count later occurrences once, without overlapping on their right side.

    para_start and para_repeat are the original and repeated starts of the
    highest-scoring pair, para_end the end of that second span (exclusive).
    All three index the original string, zero-based. Ties prefer longer,
    then later pairs. para_chars counts text characters in the second
    passage excluding separators. Similarity is measured in basis points.
    """
    offset = max(0, len(text)-_MAX_CHARS)
    s = text[offset:]
    result = dict(para_exact=0, para_near=0, para_chars=0, para_similarity_bp=0,
                  para_start=0, para_repeat=0, para_end=0, para_last_end=0,
                  para_truncated=int(bool(offset)), para_edit_checked=0,
                  para_edit_matches=0, para_edit_best_bp=0, para_edit_limited=0)
    if len(s) < 2*_MIN_CHARS:
        return result
    recent = deque(maxlen=_HISTORY)
    first = {}
    consumed = 0
    budget = _BUDGET
    edit_remaining = 32768
    for a, b, body in _passages(s):
        if a < consumed:
            continue
        n = len(body)
        if not body.isalpha() and sum(c.isalpha() for c in body) < 64:
            continue
        # Skip low-diversity fill and music-like short refrains. Simple
        # token periods are evaluated independently in the token detector.
        if len({body[i:i+3] for i in range(min(n-2, 96))}) < 28:
            continue
        pos = first.setdefault(body, (a, b))
        score = edit = 0
        halves = None
        if pos[1] <= a:
            ref, end = pos
            score = 10_000
        else:
            # Screen with spaced 5-character probes before allocating sets.
            # Counters are bounded even for adversarial near-constant prose.
            probes = tuple(body[(n-5)*j//9: (n-5)*j//9+5] for j in range(1, 9))
            for item in reversed(recent):
                start, stop, prev, grams = item
                if stop > a or 4*max(n,len(prev)) > 5*min(n,len(prev)):
                    continue
                budget -= n
                if budget < 0:
                    result['para_truncated'] = 1
                    break
                # A single shared heading is not enough for an expensive
                # comparison. Keep at least two spaced anchors in common.
                hits = 0
                for probe in probes:
                    if probe in prev:
                        hits += 1
                        if hits == 2:
                            break
                if hits < 2:
                    continue
                if halves is None:
                    halves = _halves(body)
                if grams is None:
                    item[3] = grams = _halves(prev)
                candidate = _score(grams, halves)
                if candidate <= score:
                    continue
                verified = 0
                if candidate < 7300:
                    # Several small substitutions can erase most matching
                    # trigrams. Require additional independent edit evidence.
                    length = max(n, len(prev))
                    if candidate < 5600 or length < 128:
                        continue
                    if length > 4096 or length > edit_remaining:
                        result['para_edit_limited'] = 1
                        continue
                    edit_remaining -= length
                    result['para_edit_checked'] += 1
                    verified = _edit_similarity(body, prev)
                    if verified < 8500:
                        continue
                score, ref, end, edit = candidate, start, stop, verified
                if edit or score == 10000:
                    break
        if score:
            if edit:
                result['para_edit_matches'] += 1
                result['para_edit_best_bp'] = max(edit, result['para_edit_best_bp'])
            exact = s[ref:end] == s[a:b]
            result['para_exact' if exact else 'para_near'] += 1
            result['para_last_end'] = b + offset
            consumed = b
            if (score, n) >= (result['para_similarity_bp'], result['para_chars']):
                result.update(para_similarity_bp=score, para_chars=n,
                              para_start=ref+offset, para_repeat=a+offset, para_end=b+offset)
        recent.append([a,b,body,halves])
    return result

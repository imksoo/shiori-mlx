"""Online, request-local comparison of short groups at every possible offset.

The exact path retains at most 64 original UTF-8 bytes. The independent
separator-tolerant path retains at most 16 Unicode characters. Neither needs
a word boundary. Never log the buffers, return text, or influence generation.
"""
from time import perf_counter_ns


class _Runs:
    """A run of 2*p matching units at distance p proves three copies.

    Check the original bytes at UTF-8 boundaries. In valid UTF-8 a code
    point cannot start inside another one. Thus an earlier equal symbol
    has exactly the same bytes and width, even across chunk boundaries.
    """
    def __init__(self, binary):
        limit = 64 if binary else 16
        self.limit = limit
        self.binary = binary
        self.tail = b'' if binary else ''
        self.positions = []
        self.last = [-1]*(limit+1)
        self.length = [0]*(limit+1)
        self.begin = [0]*(limit+1)
        self.index = self.flat = self.last_word = 0
        self.best = (0, 0, 0)
        self.period = self.cycles = self.span = self.at = self.end = 0

    def one(self, c, raw_at):
        symbol = c.encode('utf-8', errors='surrogatepass') if self.binary else c
        width = len(symbol)
        tail = self.tail
        before = self.index
        self.index += width
        i = self.index
        self.flat = self.flat+width if tail.endswith(symbol) else width
        if c.isalnum():
            self.last_word = i
        # No comparison at distances where the last symbol itself differs.
        # last[p] makes a gap reset only that distance, not the other runs.
        # Once the entire history is constant, no qualifying pair can
        # begin there until the symbol changes. Preserve the last full tail.
        if self.flat > self.limit:
            if not self.binary:
                self.positions.pop(0)
                self.positions.append(raw_at)
            return
        j = tail.rfind(symbol)
        while j >= 0:
            p = len(tail)-j
            if p > width:
                if self.last[p] == before:
                    self.length[p] += width
                else:
                    self.length[p] = width
                    self.begin[p] = (before-p+1 if self.binary else self.positions[j])
                self.last[p] = i
                m = self.length[p]
                # Ignore constant fill and punctuation-only decorations here.
                # Literal single-character runs have their own checks.
                if m >= 2*p and self.flat < p and i-self.last_word < p:
                    span = m+p
                    cycles = span//p
                    key = (int(cycles >= 6), span, -p)
                    if key > self.best:
                        self.best = key
                        self.period, self.cycles, self.span = p, cycles, span
                        self.at, self.end = self.begin[p], (i if self.binary else raw_at)
            j = tail.rfind(symbol, 0, j)
        self.tail = (tail+symbol)[-self.limit:]
        if not self.binary:
            if len(self.positions) == self.limit:
                self.positions.pop(0)
            self.positions.append(raw_at)

    def numbers(self, prefix, offset=0):
        return {prefix+'exact': int(bool(self.period)), prefix+'period': self.period,
                prefix+'cycles': self.cycles, prefix+'span': self.span,
                prefix+'sustained': int(self.cycles >= 6),
                prefix+'at': self.at+offset if self.period else 0,
                prefix+'end': self.end+offset if self.period else 0}


class GroupProbe:
    def __init__(self):
        self.byte = _Runs(True)
        self.group = _Runs(False)
        self.raw = self.ns = 0
        self.pending = False

    def feed(self, part):
        if not part:
            return
        start = perf_counter_ns()
        for c in part:
            self.raw += 1
            self.byte.one(c, self.raw)
            # Ignore separators only in the secondary path. Include JSON
            # line breaks split across chunks. Preserve escaped slashes.
            if self.pending:
                self.pending = False
                if c in 'rnt':
                    continue
                self.group.one('\\', self.raw-1)
                if c == '\\':
                    self.group.one(c, self.raw)
                    continue
            if c == '\\':
                self.pending = True
            elif not (c.isspace() or c in '\u200b\ufeff'):
                self.group.one(c, self.raw)
        self.ns += perf_counter_ns() - start

    def finish(self):
        if self.pending:
            self.pending = False
            self.group.one('\\', self.raw)

    def snapshot(self, tokens):
        return dict(output_tokens=tokens, byte_exact=int(bool(self.byte.period)),
                    byte_period=self.byte.period, byte_cycles=self.byte.cycles,
                    group_exact=int(bool(self.group.period)), group_period=self.group.period,
                    group_cycles=self.group.cycles,
                    sustained=int(max(self.group.cycles,self.byte.cycles) >= 6))

    def numbers(self, stream=False, offset=0):
        # Byte positions refer to the inspected buffer, not the raw character
        # indices used for tool envelopes. All reported positions are 1-based.
        prefix = 'group_stream_' if stream else 'group_'
        byte = 'byte_stream_' if stream else 'byte_'
        return {prefix+'checked': 1, prefix+'checked_n': self.raw,
                byte+'checked_n': self.byte.index, prefix+'us': self.ns//1000,
                **self.byte.numbers(byte), **self.group.numbers(prefix, offset)}


def group_counts(text, offset=0):
    probe = GroupProbe()
    probe.feed(text)
    probe.finish()
    return probe.numbers(offset=offset)


def merge_groups(row):
    # Do not infer a location in a parsed argument from a raw stream offset.
    row['group_terminal_checked'] = int(bool(row.get('group_checked')))
    row['group_partial'] = int(not row.get('completed') or not row['group_terminal_checked'])
    row['env_open_group'] = int(bool(row.get('env_open_at') and not row.get('env_limited')
        and not row.get('para_native') and row.get('group_exact')
        and row['group_at'] >= row['env_open_at']))
    for kind in ('group_', 'byte_'):
        stream = kind+'stream_'
        only = bool(row.get(stream+'exact') and not row.get(kind+'exact'))
        row[stream+'only'] = int(only)
        if only:
            for name in ('exact','period','cycles','span','sustained','at','end'):
                row[kind+name] = row[stream+name]
    # Keep the historical event counter unchanged. Signals are observations,
    # not permission to stop, resample, rewrite the response, or run a tool.
    row['repetition_detected'] = int(any(row.get(k) for k in (
        'repetition_events','loop_exact','loop_similar','char_exact','group_exact',
        'byte_exact','para_exact','para_near')))

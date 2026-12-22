"""Identify an interrupted tool turn without exposing any of its actions."""
from gemma_engine.validate_calls import OutputRejected, _expected, _canonical
from tool_protocol import OPEN, CLOSE, STOP, RESPONSE_END, MARKERS, LEGACY
from schema_guard import validated
import json
from history_guard import strip_empty_channel


class PeriodicRejection(OutputRejected):
    """An interrupted generation, never an argument parsing error."""


def literal_sources(messages, expected):
    """Yield only request-local text that could legitimately be copied."""
    for row in messages:
        if row.get("role") in ("user", "tool"):
            content = row.get("content")
            if isinstance(content, str):
                yield content
            elif isinstance(content, list):
                yield ''.join(part["text"] for part in content)
    for _, encoded in expected.entries:
        stack = [json.loads(encoded)]
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                yield item
            elif isinstance(item, (list, dict)):
                stack.extend(item if isinstance(item, list) else item.values())


class PeriodicRun:
    """Match contiguous UTF-8 bytes, independent of the tokenizer's segmentation.

    Check one exact 1 KiB window every 64 bytes. Never combine evidence
    across protocol boundaries. No whitespace or punctuation normalization.
    """
    window = 1024
    stride = 64
    max_period = 64

    def __init__(self, sources=None):
        self.sources = sources
        self.reset()

    def reset(self):
        self.buf = bytearray()
        self.period = 0
        self.span = 0
        self._credit = 0
        self._previous = 0

    def _period(self):
        # A valid period must duplicate the first 64 bytes within 64 bytes.
        # Testing the full overlap rules out accidental short-prefix matches.
        b = self.buf
        n = self.max_period
        first = b[:n]
        pos = b.find(first, 1, 2*n)
        while pos >= 0:
            if b[pos:] == b[:-pos]:
                # The sampled edges may bisect a codepoint. Ignore decorative
                # separators without letters or digits, as in the group audit.
                if any(c.isalnum() for c in b[:2*n].decode('utf-8', 'ignore')):
                    return pos
                return 0
            pos = b.find(first, pos+1, 2*n)
        return 0

    def _copy_credit(self, period):
        # Only search the prompt after a full exact match. Give a quoted
        # literal a finite allowance, never whitelist its pattern forever.
        if not self.sources:
            return 0
        sample = bytes(self.buf)
        unit = sample[:period]
        best = 0
        for text in self.sources():
            if len(text)*4 < self.window:
                continue
            data = text.encode('utf-8', 'surrogatepass')
            start = data.find(sample)
            while start >= 0:
                end = start + self.window//period*period
                while data.startswith(unit, end):
                    end += period
                best = max(best, end-start+2*period)
                start = data.find(sample, end)
        return best

    def feed(self, text):
        if self.period:
            return True
        data = text.encode('utf-8', 'surrogatepass')
        i = 0
        while i < len(data):
            n = min(len(data)-i, self.window-len(self.buf))
            self.buf.extend(data[i:i+n])
            i += n
            if len(self.buf) != self.window:
                break
            p = self._period()
            if p and p == self._previous:
                self.span += self.stride
            elif p:
                self.span = self.window
                self._credit = self._copy_credit(p)
            self._previous = p
            if p and self.span > self._credit:
                self.period = p
                return True
            del self.buf[:self.stride]
        return False


class PrefixRun:
    """A long run of one ID before any call on a tool-result continuation.

    Keep this separate from TailMonitor. There is no action to preserve before
    the first opening marker. Never treat a string inside an argument as text.
    """
    limit = 256

    def __init__(self):
        self.last = None
        self.count = 0
        self.disabled = False
        self.stalled = False

    def push(self, token):
        if self.disabled:
            return False
        if token in (OPEN, CLOSE, RESPONSE_END) or token in STOP:
            self.disabled = True
            return False
        self.count = self.count + 1 if token == self.last else 1
        self.last = token
        self.stalled = self.count >= self.limit
        return self.stalled


class TailMonitor:
    """Only detect exact periodic degeneration after a tool has closed.

    An interruption is a failed attempt. A candidate reply must be independently
    generated from the original prompt and have its own natural stopping ID.
    """
    def __init__(self):
        self.open = False
        self.closed = 0
        self.spans = [0]*129
        self.tail = []
        self.period = 0

    def push(self, token):
        if token == OPEN:
            self.open = True
            self.spans = [0]*129
            self.tail.clear()
        elif token == CLOSE and self.open:
            self.closed += 1
            self.open = False
            return False
        if self.open or not self.closed:
            return False
        for p in range(1, len(self.tail)+1):
            self.spans[p] = self.spans[p]+1 if self.tail[-p]==token else 0
            if self.spans[p]+p >= max(512, 8*p):
                self.period = p
                return True
        if len(self.tail)==128:
            self.tail.pop(0)
        self.tail.append(token)
        return False


def intent(ids, decode, tools, *, repeated):
    """Comparison witness only. This value can never be sent to a caller.

    Require exact 48/49-backed, schema-valid calls. Do not reinterpret missing
    arguments, half calls, duplicate opens, textual markers or mixed prefixes.
    """
    definitions = {t['function']['name']: t['function'].get('parameters') for t in tools}
    if len(definitions)!=len(tools):
        raise OutputRejected()
    pairs=[]
    start=None
    stray=0
    rest=[]
    body=ids[:-1] if ids and ids[-1] in STOP else ids
    source=decode(body)
    if (any(s in source for s in LEGACY+MARKERS[2:]) or
            source.count(MARKERS[0])!=body.count(OPEN) or
            source.count(MARKERS[1])!=body.count(CLOSE)):
        raise OutputRejected()
    for i,x in enumerate(body):
        if x==OPEN:
            prefix=decode(rest)
            if not pairs:
                prefix=strip_empty_channel(prefix)
            if start is not None or prefix.strip():
                raise OutputRejected()
            start=i
            rest.clear()
        elif x==CLOSE:
            if start is None:
                if not pairs:
                    raise OutputRejected()
                stray+=1
                continue
            try:
                (name,args),=list(_expected(decode(body[start:i+1]),None))
                if not validated(definitions[name],json.loads(args)):
                    raise OutputRejected()
            except (ValueError,TypeError,KeyError,RecursionError):
                raise OutputRejected() from None
            pairs.append((name,args))
            start=None
        elif x in STOP or x==RESPONSE_END:
            raise OutputRejected()
        elif start is None:
            rest.append(x)
    if not pairs or start is not None or (not repeated and
            (not stray or decode(rest).strip() or ids[-1] not in STOP)):
        raise OutputRejected()
    return pairs


def matches(pairs, reply):
    msg = reply['message']
    return (reply['finish_reason']=='tool_calls' and not (msg.get('content') or '').strip()
            and pairs == [_canonical(c['function']['name'], c['function']['arguments'])
                          for c in msg.get('tool_calls',())])


def interrupted_target(ids, decode, tools, expected):
    """Only permit a new draw for a known, verifiable target.

    Never infer the intent of an incomplete shell command or patch. A fully
    specified client plan is checked again against the entire replacement.
    """
    i=ids.index(OPEN)
    if strip_empty_channel(decode(ids[:i])).strip():
        return None
    name,sep,rest=decode(ids[i+1:i+1025]).partition('{')
    if not sep:
        return None
    labels=[t['function']['name'] for t in tools]
    matches=[label for label in labels if name in (label,'call:'+label)]
    if len(matches)!=1:
        return None
    label=matches[0]
    if expected.entries:
        if len(expected.entries)==1 and expected.entries[0][0]==label:
            return (label,None)
        return None
    if label in ('read','lookup','search','list_directory'):
        return (label,None)
    # The first argument is fully delimited. Compare this literal exactly,
    # never repair partial JSON, fill missing fields, or execute the proposal.
    if label=='write' and rest.startswith('file_path:<|"|>'):
        dest,sep,tail=rest[len('file_path:<|"|>'):].partition('<|"|>')
        if sep and tail.startswith(',content:<|"|>') and dest and not any(
                c in dest for c in ('\\','\n','\r','\0','<','>')):
            return (label,dest)
    return None


def retry_consistent(target,pairs):
    label,dest=target
    if len(pairs)!=1 or pairs[0][0]!=label:
        return False
    if dest is None:
        return True
    args=json.loads(pairs[0][1])
    return set(args)=={'file_path','content'} and args['file_path']==dest

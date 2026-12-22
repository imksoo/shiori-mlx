"""Request-local, count-only diagnostics for a final, already generated response.

This scanner never parses or repairs arguments, invokes tools, or changes output.
"Complete" means a matching outer marker was seen outside a quoted value. Use
the parser's counters independently for validity and the model's finish reason
for truncation. Positions are one-based Unicode character offsets, not tokens.
"""
import re

_END = {"<|tool_call>": "<tool_call|>", "<tool_call>": "</tool_call>"}
_QUOTES = '<|"|>'
_CLOSE = {"{": "}", "(": ")", "[": "]"}
_OPEN = re.compile(r"<\|tool_call>|<tool_call>|<think>")
_PART = re.compile(r"""<\|tool_call>|<tool_call>|<tool_call\|>|</tool_call>|<\|"\|>|[][(){}"']""")
_ESCAPED = {'"': re.compile(r'\\.|"', re.S), "'": re.compile(r"\\.|'", re.S)}
_MAX_CHARS = 262144
_MAX_PARTS = 32768
_MAX_DEPTH = 64


def _quote_end(text, start, delim):
    if delim == _QUOTES:
        at = text.find(delim, start)
        return at + len(delim) if at >= 0 else -1
    # Each escaped pair advances the search. No search crosses the closing quote.
    for hit in _ESCAPED[delim].finditer(text, start):
        if text[hit.start()] == delim:
            return hit.end()
    return -1


def envelope_counts(text):
    """Report complete, restarted and trailing open envelopes, using bounded state.

    env_unfinished counts abandoned envelopes too. Only the open envelope at
    the end contributes tail flags. A scan limit suppresses tail inference.
    """
    out = dict(env_starts=0, env_complete=0, env_unfinished=0, env_nested=0,
               env_closed_unbalanced=0, env_open_at=0, env_open_chars=0,
               env_in_string=0, env_in_args=0, env_before_args=0,
               env_missing_close=0, env_partial_close=0, env_partial_open=0,
               env_close_in_string=0, env_limited=0)
    if not text:
        return out
    if not isinstance(text, str) or len(text) > _MAX_CHARS:
        out["env_limited"] = 1
        return out

    i = 0
    end = None
    stack = []
    for _ in range(_MAX_PARTS):
        hit = (_PART if end else _OPEN).search(text, i)
        if hit is None:
            break
        token = hit[0]
        i = hit.end()
        if token == "<think>":
            # The service shields markup in complete thought blocks.
            at = text.find("</think>", i)
            if at < 0:
                out["env_limited"] = 1
                return out
            i = at + len("</think>")
        elif token in _END:
            if end:
                out["env_nested"] += 1
                out["env_unfinished"] += 1
            out["env_starts"] += 1
            end = _END[token]
            opening = hit.start()
            seen_args = malformed = False
            stack.clear()
        elif token == end:
            out["env_complete"] += 1
            out["env_closed_unbalanced"] += int(bool(stack) or malformed)
            end = None
        elif token in _CLOSE:
            if len(stack) == _MAX_DEPTH:
                out["env_limited"] = 1
                return out
            stack.append(_CLOSE[token])
            seen_args = True
        elif token in ("}", "]", ")"):
            if not stack or stack.pop() != token:
                malformed = True
        elif stack and token in (_QUOTES, '"', "'"):
            if token == "'":
                j = hit.start() - 1
                while j > opening and text[j].isspace():
                    j -= 1
                if text[j] not in ":=,[{(":
                    continue
            at = _quote_end(text, i, token)
            if at < 0:
                out["env_in_string"] = 1
                out["env_close_in_string"] = int(text.find(end, i) >= 0)
                break
            i = at
    else:
        out["env_limited"] = 1
        return out

    if end:
        out["env_unfinished"] += 1
        out["env_open_at"] = opening + 1
        out["env_open_chars"] = len(text) - opening
        out["env_in_args"] = int(bool(stack))
        out["env_before_args"] = int(not seen_args)
        out["env_missing_close"] = int(seen_args and not stack and not malformed)
        if not out["env_in_string"]:
            out["env_partial_close"] = int(any(text.endswith(end[:k]) for k in range(1, len(end))))
    else:
        # Shorter suffixes like a stray '<' in prose are too ambiguous.
        out["env_partial_open"] = int(any(text.endswith(tag[:k]) for tag in _END
                                         for k in range(5, len(tag))))
    return out

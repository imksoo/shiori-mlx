"""Validate a whole generated action batch before exposing any call to the client."""
import json
import re

from .envelope_audit import envelope_counts
from .tool_audit import check


class OutputRejected(Exception):
    """Stable, content-free error shared by both transports."""

    def __init__(self, code="invalid_tool_call"):
        super().__init__(code)
        self.code = code

    def response(self):
        return {"error": {"type": "server_error", "code": self.code,
                          "message": "The generated response could not be verified."}}


def _require(condition):
    if not condition:
        raise OutputRejected()


def _unique(pairs):
    out = dict(pairs)
    _require(len(out) == len(pairs))
    return out


def _object(data):
    if isinstance(data, str):
        data = json.loads(data, object_pairs_hook=_unique)
    _require(isinstance(data, dict))
    return data


def _canonical(name, args):
    # Comparing serialized objects distinguishes 1, 1.0 and True, and rejects
    # NaN / Infinity even in nested collections.
    return name, json.dumps(_object(args), allow_nan=False, sort_keys=True)


# Translate only bare Gemma keys and quoted strings. Leave commas, brackets
# and all values for strict JSON parsing. Repaired guesses are never commands.
_TOKEN = re.compile(r'<\|"\|>(.*?)<\|"\|>|"(?:\\.|[^"\\])*"|(?<=[{,])\s*([\w.:-]+)(?=\s*:)', re.S)
_ENVELOPE = re.compile(r'<\|tool_call>(.*?)<tool_call\|>|<tool_call>(.*?)</tool_call>', re.S)
_GEMMA = re.compile(r'(?:(?:call)?:)?([\w.:-]+)(\{.*\})', re.S)


class CallTrace:
    """Compare raw generated call spans with canonical calls in this request.

    The Gemma adapter preserves these delimiters in both representations.
    clean_special_tokens() can remove text in an argument before final parsing.
    Ignore formatting outside the envelopes; never store a trace in metrics.
    """
    _begin = re.compile(r'<\|tool_call>|<tool_call>')
    _overlap = len("<|tool_call>") - 1

    def __init__(self):
        self.tail = ""
        self.parts = []

    def feed(self, delta):
        if self.parts:
            self.parts.append(delta)
        else:
            text = self.tail + delta
            start = self._begin.search(text)
            if start:
                self.parts.append(text[start.start():])
            else:
                self.tail = text[-self._overlap:]
        return bool(self.parts)

    def matches(self, text):
        # Match each envelope in order, byte-for-byte. No comparisons of prose,
        # including turn-end control symbols and whitespace outside the calls.
        raw = "".join(self.parts)
        position = 0
        for envelope in _ENVELOPE.finditer(text):
            start = self._begin.search(raw, position)
            if not start or not raw.startswith(envelope[0], start.start()):
                return False
            position = start.start() + len(envelope[0])
        return not self._begin.search(raw, position)


def _expected(source, marker):
    def encode(match):
        if match[1] is not None:
            return json.dumps(match[1])
        return json.dumps(match[2]) if match[2] else match[0]

    for match in _ENVELOPE.finditer(source):
        if match[1] is not None:
            payload = match[1].replace(marker, "<") if marker else match[1]
            call = _GEMMA.fullmatch(payload.strip())
            _require(call)
            yield _canonical(call[1], _TOKEN.sub(encode, call[2]))
        else:
            call = _object(match[2].replace(marker, "<") if marker else match[2])
            yield _canonical(call["name"], call["arguments"])


def native_candidates(native):
    # The vendor converter logs invalid argument strings. Do not pass any to
    # it. validate_calls still checks the original, unfiltered native batch.
    out = []
    for entry in native:
        try:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                continue
            _canonical(entry["name"], entry["arguments"])
            out.append(entry)
        except (ValueError, TypeError, KeyError, RecursionError, OutputRejected):
            continue
    return out


def _arguments(schema, name, fields):
    state = check(schema, fields)
    _require(state != "invalid")
    if state == "unchecked" and schema is not None:
        # Never fetch references or evaluate unsupported patterns. Still check
        # the top-level required list and supported property constraints.
        _require(isinstance(schema, dict))
        required = schema.get("required", [])
        _require(isinstance(required, list) and all(k in fields for k in required))
        props = schema.get("properties", {})
        _require(isinstance(props, dict))
        for key in fields.keys() & props.keys():
            spec = props[key]
            if isinstance(spec, dict) and "type" in spec:
                part = {"type": spec["type"]}
                _require(check({"properties": {key: part}}, fields) == "valid")
    if name in ("read", "write", "edit"):
        if (schema is None or "file_path" in schema.get("properties", {})
                or "file_path" in schema.get("required", [])):
            path = fields.get("file_path")
            _require(isinstance(path, str) and path.strip())


def validate_calls(item, tools, source, parsed_count, verified, errors, marker):
    """No parser recovery, missing members, or partial batches may escape."""
    try:
        native = getattr(item, "tool_calls", None)
        _require(not errors and parsed_count == len(verified))
        _require(verified or item.finish_reason != "tool_calls")
        if native:
            expected = [_canonical(c["name"], c["arguments"]) for c in native]
            _require(not ("<|tool_call>" in source or "<tool_call>" in source))
        elif verified or "<|tool_call>" in source or "<tool_call>" in source:
            counts = envelope_counts(source)
            _require(not any(counts[k] for k in ("env_unfinished", "env_nested",
                         "env_closed_unbalanced", "env_partial_open", "env_limited")))
            _require(len(verified) == counts["env_complete"])
            expected = list(_expected(source, marker))
        else:
            _require(not (item.finish_reason == "length" and envelope_counts(source)["env_partial_open"]))
            return
        _require(verified and item.finish_reason != "length")
        _require(len(verified) == len(expected))
        definitions = {t["function"]["name"]: t["function"].get("parameters") for t in tools}
        _require(len(definitions) == len(tools))
        ids = set()
        for call, original in zip(verified, expected):
            _require(call["id"] and call["id"] not in ids)
            ids.add(call["id"])
            fn = call["function"]
            name, fields = fn["name"], _object(fn["arguments"])
            _require(name in definitions and original == _canonical(name, fields))
            _arguments(definitions[name], name, fields)
    except (ValueError, TypeError, KeyError, RecursionError, AttributeError):
        raise OutputRejected() from None

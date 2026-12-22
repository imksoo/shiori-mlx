"""Gemma direct tool turns. Never infer an action from decoded prose."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from gemma_engine.validate_calls import OutputRejected
from schema_guard import validated

OPEN, CLOSE, RESPONSE, RESPONSE_END = 48, 49, 50, 51
STOP = frozenset((1, 106, RESPONSE))
AFTER = tuple(sorted(STOP | {OPEN}))
MARKERS = ('<|tool_call>', '<tool_call|>', '<|tool_response>', '<tool_response|>')
LEGACY = ('<tool_call>', '</tool_call>')


def bind(tokenizer, directory):
    # Refuse to apply this checkpoint's protocol to a different vocabulary.
    for name in ('config.json', 'generation_config.json'):
        data = json.loads((Path(directory) / name).read_bytes())
        ids = data.get('eos_token_id')
        if (not isinstance(ids, list) or not all(type(x) is int for x in ids)
                or frozenset(ids) != STOP):
            raise ValueError('unexpected Gemma stop IDs')
    if tokenizer.eos_token_id != 1:
        raise ValueError('unexpected primary stop ID')
    for label, code in zip(MARKERS + ('<turn|>',), (48, 49, 50, 51, 106), strict=True):
        if tokenizer.encode(label, add_special_tokens=False) != [code]:
            raise ValueError('unexpected Gemma vocabulary')
    tokenizer._gemma_stop_ids = STOP
    return tokenizer


@dataclass
class Batch:
    """Only between calls: allow another call or a real model-selected stop.

    Preserve a small amount of whitespace. Never alter argument tokens. An
    unknown token at this boundary requires a *new* target prediction. There
    is no parser fallback for invalid, rejected, or truncated token streams.
    """
    tokenizer: object
    between: bool = False
    gaps: int = 0
    resampled: int = 0
    replayed: int = 0
    orphan: int = 0
    min_mass_bp: int = 10000
    constrain_transitions: bool = True

    def accepts(self, tok):
        if not self.between or tok in AFTER:
            return True
        if tok in (CLOSE, RESPONSE_END) or self.gaps >= 8:
            return False
        return self.tokenizer.decode([tok], skip_special_tokens=False).isspace()

    def commit(self, tok):
        if not self.constrain_transitions:
            return
        if tok == CLOSE:
            self.between = True
            self.gaps = 0
        elif tok in AFTER:
            self.between = False
        elif self.between:
            self.gaps += 1

    def select(self, proposed, scores, sample):
        """Resample in the grammar only with meaningful target-model support.

        scores is a callable because a rejected speculative prediction needs a
        clean target KV rebuilt from committed IDs. No forced end on low mass.
        """
        if self.accepts(proposed):
            return proposed
        self.orphan += int(proposed == CLOSE)
        raw = scores()
        if len(raw) != len(AFTER) or any(math.isnan(x) or x == math.inf for x in raw):
            raise OutputRejected('bad_boundary_logits')
        mass = sum(math.exp(min(0., x)) for x in raw)
        self.min_mass_bp = min(self.min_mass_bp, round(mass * 10000))
        # Conservative experimental threshold. It does not certify intent.
        if mass < 0.05:
            raise OutputRejected('unsupported_boundary')
        chosen = sample()
        if chosen not in AFTER or not math.isfinite(raw[AFTER.index(chosen)]):
            raise OutputRejected('bad_boundary_sample')
        self.resampled += 1
        return chosen


def validate_ids(ids, source, reply, tools, decode):
    """Match each native span to a call in order, including the full body."""
    from gemma_engine.validate_calls import _expected
    calls = reply['message'].get('tool_calls', [])
    if not calls and not (reply['message'].get('content') or '').strip():
        raise OutputRejected('empty_reply')
    if not calls and ids and ids[-1] == RESPONSE:
        raise OutputRejected('unexpected_response')
    label_count = [source.count(t) for t in MARKERS]
    if (any(t in source for t in LEGACY)
            or label_count != [len(calls), len(calls), 0, 0]):
        raise OutputRejected('textual_tool_marker')
    opened = None
    spans = []
    for i, tok in enumerate(ids):
        if tok == OPEN:
            if opened is not None:
                raise OutputRejected('nested_call')
            opened = i
        elif tok == CLOSE:
            if opened is None:
                raise OutputRejected('orphan_close')
            spans.append((opened, i+1))
            opened = None
        elif tok == RESPONSE_END or (tok in STOP and i != len(ids)-1):
            raise OutputRejected('unexpected_control')
    if opened is not None or len(spans) != len(calls):
        raise OutputRejected('incomplete_call')
    if not calls:
        return
    if not ids or ids[-1] not in STOP or reply['finish_reason'] != 'tool_calls':
        raise OutputRejected('no_tool_stop')
    schemas = {t['function']['name']: t['function'].get('parameters') for t in tools}
    for (a, b), call in zip(spans, calls, strict=True):
        fn = call['function']
        try:
            pair = list(_expected(decode(ids[a:b]), None))
            if pair != [(fn['name'], fn['arguments'])]:
                raise OutputRejected('span_mismatch')
            args = json.loads(fn['arguments'])
            schema = schemas[fn['name']]
            if not validated(schema, args):
                raise OutputRejected('unverified_schema')
        except (ValueError, TypeError, KeyError, RecursionError):
            raise OutputRejected('invalid_call') from None

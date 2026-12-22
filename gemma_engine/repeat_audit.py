"""Compare completed tool turns in one supplied history. No identifiers in metrics.

This is passive. Neither the model, the client's calls nor any tool is invoked.
No prompt, response, argument, digest or session reference survives the call.
"""
import json
from .tool_audit import is_mutation

MAX_TURNS = 16
MAX_CALLS = 16


def _turn(calls):
    if not isinstance(calls, list) or not 1 <= len(calls) <= MAX_CALLS:
        return None
    batch = []
    for call in calls:
        fn = call.get('function') if isinstance(call, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get('name'), str):
            return None
        args = fn.get('arguments')
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, RecursionError):
                return None
        if not isinstance(args, dict):
            return None
        # Canonical JSON distinguishes booleans from integers and keeps arrays ordered.
        try:
            canonical = json.dumps(args, sort_keys=True, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError, RecursionError):
            return None
        batch.append((fn['name'], canonical, is_mutation(fn['name'], args)))
    return tuple(batch)


def _history(messages):
    # A tool result must be linked to each call. Stop at an instruction,
    # ambiguous result or a non-tool answer. Use IDs only for result pairing.
    i = len(messages)
    while i and messages[i-1].get('role') == 'tool':
        replies = {}
        while i and messages[i-1].get('role') == 'tool':
            i -= 1
            key = messages[i].get('tool_call_id')
            body = messages[i].get('content')
            if (not isinstance(key, str) or not key or key in replies
                    or not isinstance(body, str) or len(replies) >= MAX_CALLS):
                return
            replies[key] = body
        if not i or messages[i-1].get('role') != 'assistant':
            return
        i -= 1
        calls = messages[i].get('tool_calls')
        turn = _turn(calls)
        if turn is None or len(turn) != len(replies):
            return
        ids = [c.get('id') for c in calls]
        if not all(isinstance(k, str) for k in ids) or set(ids) != replies.keys():
            return
        yield turn, tuple(replies[k] for k in ids)


def _run(seq):
    n = 1
    for elem in seq[1:]:
        if elem != seq[0]:
            break
        n += 1
    return n


def _period(seq):
    for p in range(1, min(4, len(seq)//3) + 1):
        n = p
        while n < len(seq) and seq[n] == seq[n-p]:
            n += 1
        if n >= 3*p:
            return p, n
    return 0, 0


def repeat_counts(messages, returned):
    """Report the suffix through the proposed call. Its result is still unknown."""
    if not returned:
        return {}
    current = _turn(returned)
    if current is None:
        return {'tool_comparison_unavailable': 1}
    from itertools import islice
    pairs = list(islice(_history(messages), MAX_TURNS))
    turns = [current] + [t for t, _ in pairs]
    names = [tuple(v[0] for v in t) for t in turns]
    exact = _run(turns)
    p, n = _period(turns)
    rp, rn = _period(pairs)
    prior = [i for i, x in enumerate(turns[1:], 1) if x == current]
    return dict(tool_history_compared=len(pairs), tool_same_name_run=_run(names),
                tool_same_args_run=exact, tool_same_result_run=_run(pairs) if exact > 1 else 0,
                tool_repeat_distance=prior[0] if prior else 0,
                tool_repeat_mutation=int(bool(prior) and any(v[2] for v in current)),
                tool_cycle_period=p, tool_cycle_turns=n, tool_result_cycle_period=rp,
                tool_result_cycle_turns=rn)

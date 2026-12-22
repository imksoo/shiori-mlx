"""Lossless tool/result pairing for the local text-only Gemma 4 chat template.

Call after normalize_history on a private copy of the input. This module never
calls a tool, loads a model, logs content or changes the tokenizer.
"""

from copy import deepcopy
import json
import math
import re

from gemma_engine.history import normalize_history as _base_normalize


_NAME = re.compile(r"[\w.:-]+")
_CONTROL = re.compile(
    r'<(?:bos|eos|\|think\||\|"\||\|(?:turn|channel|tool|tool_call|tool_response)'
    r'|(?:turn|channel|tool|tool_call|tool_response)\|)>'
)
_OPEN_CALL, _CLOSE_CALL = "<|tool_call>", "<tool_call|>"
_OPEN_RESULT, _CLOSE_RESULT = "<|tool_response>", "<tool_response|>"


def _text(value):
    if not isinstance(value, str) or _CONTROL.search(value):
        raise ValueError("unsupported text or reserved Gemma control token")


def _arguments(value, depth=0):
    # Names and keys are interpolated without quotes by this particular template.
    if depth > 64:
        raise ValueError("tool argument nesting too deep")
    has_null = value is None
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not _NAME.fullmatch(key):
                raise ValueError("unsupported historical tool argument key")
            has_null |= _arguments(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            has_null |= _arguments(item, depth + 1)
    elif isinstance(value, str):
        _text(value)
    elif value is not None and not isinstance(value, int) and not (
        isinstance(value, float) and math.isfinite(value)
    ):
        raise ValueError("non-JSON historical tool argument")
    return has_null


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate argument key")
    return obj


def strip_empty_channel(text):
    """Only the empty Gemma thought header at the start of assistant text."""
    return text.removeprefix('<|channel>thought\n<channel|>') if isinstance(text, str) else text


def normalize_history(rows):
    """Drop-in normalization for private rows before any lossy JSON decoding."""
    if not isinstance(rows, list):
        raise ValueError("invalid history")
    changes = []
    decoded = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid history row")
        calls = row.get("tool_calls")
        if calls is None:
            continue
        if not isinstance(calls, list):
            raise ValueError("invalid history calls")
        normalized = []
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if isinstance(args, str):
                try:
                    args = json.loads(args, object_pairs_hook=_unique)
                except (ValueError, RecursionError):
                    raise ValueError("invalid or duplicate historical argument key") from None
                call = {**call, "function": {**fn, "arguments": args}}
                decoded += 1
            if not isinstance(args, dict):
                raise ValueError("historical arguments must be an object")
            _arguments(args)
            normalized.append(call)
        changes.append((row, normalized))
    # Reject an entire malformed history before applying any replacements.
    for row, normalized in changes:
        row["tool_calls"] = normalized
    for row in rows:
        if row.get("role") == "assistant" and "content" in row:
            row["content"] = strip_empty_channel(row["content"])
    stats = _base_normalize(rows)
    stats["history_tool_arguments_decoded"] += decoded
    return stats


def _batch(calls, seen):
    expected = {}
    has_null = False
    for call in calls:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise ValueError("invalid historical tool call")
        key, fn = call.get("id"), call.get("function")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("missing or duplicate historical tool call ID")
        if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), dict):
            raise ValueError("invalid historical tool arguments")
        name = fn.get("name")
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("invalid historical tool name")
        has_null |= _arguments(fn["arguments"])
        expected[key] = name
        seen.add(key)
    return expected, has_null


def _arrange(rows, *, allow_custom):
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty history")
    for row in rows:
        if not isinstance(row, dict) or row.get("role") not in ("assistant", "system", "user", "tool"):
            raise ValueError("unsupported history row")
        role, calls = row["role"], row.get("tool_calls")
        if calls is not None and (not isinstance(calls, list) or (calls and role != "assistant")):
            raise ValueError("invalid tool_calls field")
        if row.get("tool_responses") or row.get("reasoning") or row.get("reasoning_content"):
            raise ValueError("unsupported parallel history representation")
        if role != "tool" and row.get("tool_call_id") is not None:
            raise ValueError("unexpected tool_call_id")
        if not calls or row.get("content") is not None:
            _text(row.get("content"))

    out, seen, custom = [], set(), False
    i = 0
    while i < len(rows):
        row = rows[i]
        i += 1
        if row["role"] == "tool":
            raise ValueError("orphan historical tool result")
        calls = row.get("tool_calls")
        if row["role"] == "assistant" and (
            (calls and row.get("content")) or (out and out[-1]["role"] == "assistant")
        ):
            # The stock template places mixed prose after the tool results and
            # suppresses the opener after an already closed assistant turn.
            if not allow_custom:
                raise ValueError("this history needs the guarded template renderer")
            custom = True
        out.append(row)
        if not calls:
            continue

        expected, has_null = _batch(calls, seen)
        if has_null:
            if not allow_custom:
                raise ValueError("null arguments need the guarded template renderer")
            custom = True
        results, notices = {}, []
        while i < len(rows) and len(results) < len(expected):
            item = rows[i]
            if item["role"] == "system":
                notices.append(item)
            elif item["role"] == "tool":
                key = item.get("tool_call_id")
                if not isinstance(key, str) or key not in expected or key in results:
                    raise ValueError("unmatched or repeated historical tool result")
                if item.get("name") is not None and item["name"] != expected[key]:
                    raise ValueError("historical tool result name mismatch")
                results[key] = item
            else:
                break
            i += 1
        if len(results) != len(expected):
            raise ValueError("incomplete historical tool batch")

        # The template omits IDs. Same-name results must be in call order.
        out.extend(results[key] for key in expected)
        # Gemma requires consecutive results. Keep intervening system notices
        # in their original relative order, before the next user/model message.
        if notices or (i < len(rows) and rows[i]["role"] in ("system", "user")):
            # An empty assistant continuation closes the pending model turn
            # exactly once before the next turn without inserting any text.
            out.append({"role": "assistant", "content": ""})
        out.extend(notices)
    return out, custom


def prepare(rows):
    """Return stock-template-compatible rows, or fail if not representable."""
    return _arrange(rows, allow_custom=False)[0]


def _adapt(template):
    """Make a request-local template for otherwise unrepresentable history."""
    if not isinstance(template, str):
        raise ValueError("missing Gemma template")
    substitutions = (
        ("{%- elif argument is boolean -%}",
         "{%- elif argument is none and not escape_keys -%}null"
         "{%- elif argument is boolean -%}"),
        ("{%- if message['tool_calls'] -%}",
         "{%- if message['tool_calls'] -%}"
         "{{- message.get('content') or '' -}}"),
        ("{%- if message['content'] is string -%}",
         "{%- if message.get('tool_calls') -%}"
         "{%- elif message['content'] is string -%}"),
        ("(role == 'model' and prev_nt.role == 'assistant')",
         "(role == 'model' and prev_nt.role == 'assistant' and "
         "loop_messages[loop.index0 - 1]['role'] == 'tool')"),
    )
    for old, new in substitutions:
        if template.count(old) != 1:
            raise ValueError("unexpected Gemma template")
        template = template.replace(old, new)
    return template


def render(tokenizer, rows, tools=None):
    """Apply the local template, verifying all result envelopes before prefill."""
    from gemma_engine.validate_calls import OutputRejected, _canonical, _expected

    ordered, custom = _arrange(rows, allow_custom=True)
    kwargs = {"chat_template": _adapt(tokenizer.chat_template)} if custom else {}
    text = tokenizer.apply_chat_template(
        ordered, tools=deepcopy(tools) or None, tokenize=False,
        add_generation_prompt=True, enable_thinking=False, **kwargs,
    )
    # Reconcile against the *rendered* prompt. An input accounting check on
    # tokens alone cannot detect a dropped tool response at this stage.
    expected = 0
    cursor = 0
    for i, row in enumerate(ordered):
        calls = row.get("tool_calls") or ()
        for call in calls:
            prefix = _OPEN_CALL + "call:" + call["function"]["name"] + "{"
            at = text.find(_OPEN_CALL, cursor)
            if at < 0 or not text.startswith(prefix, at):
                raise ValueError("tool call missing from history template")
            end = text.find(_CLOSE_CALL, at)
            if end < 0:
                raise ValueError("unterminated historical tool call")
            cursor = end + len(_CLOSE_CALL)
            fn = call["function"]
            try:
                same = list(_expected(text[at:cursor], None)) == [_canonical(fn["name"], fn["arguments"])]
            except (OutputRejected, ValueError, TypeError, RecursionError, KeyError):
                same = False
            if not same:
                raise ValueError("historical call arguments changed during rendering")
        for offset, call in enumerate(calls, 1):
            name = call["function"]["name"]
            value = ordered[i + offset]["content"]
            block = _OPEN_RESULT + "response:" + name + '{value:<|"|>' + value + '<|"|>}' + _CLOSE_RESULT
            if not text.startswith(block, cursor):
                raise ValueError("tool result missing or changed in history template")
            cursor += len(block)
            expected += 1
    if any(text.count(mark) != expected for mark in (_OPEN_CALL, _CLOSE_CALL, _OPEN_RESULT, _CLOSE_RESULT)):
        raise ValueError("unexpected tool history delimiters")
    if text.count("<|turn>") != text.count("<turn|>") + 1:
        raise ValueError("unbalanced Gemma turns")
    suffix = _CLOSE_RESULT if ordered[-1]["role"] == "tool" else "<|turn>model\n<|channel>thought\n<channel|>"
    if not text.endswith(suffix):
        raise ValueError("missing Gemma generation boundary")
    return text

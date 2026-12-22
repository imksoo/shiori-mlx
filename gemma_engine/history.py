"""Normalize only previous assistant tool calls for the Gemma template."""

import json
import re

_EMPTY_ONLY = re.compile(r"\s*(?:<think>\s*</think>\s*)+")


def normalize_history(messages):
    """The API has already copied message rows. Copy nested calls before editing."""
    removed = decoded = 0
    for row in messages:
        calls = row.get("tool_calls")
        if row["role"] != "assistant" or not isinstance(calls, list) or not calls:
            continue
        text = row.get("content")
        if isinstance(text, str) and _EMPTY_ONLY.fullmatch(text):
            removed += text.count("<think>")
            row["content"] = None
        row["tool_calls"] = list(calls)
        for index, call in enumerate(calls):
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
                continue
            try:
                obj = json.loads(fn["arguments"])
            except (ValueError, RecursionError):
                continue
            if isinstance(obj, dict):
                row["tool_calls"][index] = {**call, "function": {**fn, "arguments": obj}}
                decoded += 1
    return {"history_empty_think_blocks_removed": removed, "history_tool_arguments_decoded": decoded}

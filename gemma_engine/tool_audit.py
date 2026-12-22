"""Request-local counters only. Never persist names, arguments or diagnostics."""
import json
from jsonschema import Draft202012Validator

_SIMPLE = {"type", "required", "enum", "const", "minimum", "maximum", "exclusiveMinimum",
           "exclusiveMaximum", "minLength", "maxLength", "minItems", "maxItems",
           "minProperties", "maxProperties", "title", "description", "default", "examples"}
_MUTATIONS = {"write", "edit", "write_file", "edit_file", "save_file", "apply_patch"}


def supported(schema, depth=0):
    # No external lookups, regex evaluation or unbounded schema recursion.
    if depth > 12:
        return False
    if isinstance(schema, bool):
        return True
    if not isinstance(schema, dict):
        return False
    for key, value in schema.items():
        if key in _SIMPLE:
            continue
        if key == "properties" and isinstance(value, dict):
            children = value.values()
        elif key in ("items", "additionalProperties"):
            children = [value]
        elif key in ("oneOf", "anyOf", "allOf") and isinstance(value, list):
            children = value
        else:
            return False
        if not all(supported(child, depth + 1) for child in children):
            return False
    return True


def check(schema, args):
    if schema is None or not isinstance(args, dict):
        return "unchecked" if isinstance(args, dict) else "invalid"
    try:
        if not supported(schema):
            return "unchecked"
        Draft202012Validator.check_schema(schema)
        return "valid" if Draft202012Validator(schema).is_valid(args) else "invalid"
    except Exception:
        return "unchecked"


def is_mutation(name, fields):
    return isinstance(name, str) and (name in _MUTATIONS or (
        name == "str_replace_editor" and fields.get("command") in ("create", "insert", "str_replace")))


def collect(tools, item, parsed_count, returned, errors):
    schemas = {t["function"]["name"]: t["function"].get("parameters") for t in tools}
    native = len(item.tool_calls or ())
    markers = 0 if native else sum((item.text or "").count(tag) for tag in ("<|tool_call>", "<tool_call>"))
    counts = dict(tool_definitions=len(tools), tool_calls_parsed=parsed_count,
                  tool_calls_returned=len(returned), tool_calls_unknown=parsed_count-len(returned),
                  tool_native_dropped=max(0, native-parsed_count), tool_parser_errors=len(errors),
                  tool_unparsed_markup=int(bool(markers and not parsed_count)),
                  tool_args_valid=0, tool_args_invalid=0, tool_args_unchecked=0,
                  tool_bad_file_path=0, tool_mutations_returned=0, tool_mutations_invalid=0)
    for call in returned:
        fn = call["function"]
        name = fn["name"]
        try:
            args = json.loads(fn["arguments"])
        except (ValueError, TypeError, RecursionError):
            args = None
        state = check(schemas.get(name), args)
        counts["tool_args_" + state] += 1
        fields = args if isinstance(args, dict) else {}
        if name in ("read", "write", "edit"):
            path = fields.get("file_path")
            counts["tool_bad_file_path"] += int(not isinstance(path, str) or not path.strip())
        if is_mutation(name, fields):
            counts["tool_mutations_returned"] += 1
            counts["tool_mutations_invalid"] += int(state == "invalid")
    return counts


def history_counts(messages):
    """Count mutation IDs and matching result envelopes, never infer success."""
    pending = set()
    total = matched = empty = 0
    for msg in messages:
        if msg["role"] == "assistant":
            for call in msg.get("tool_calls") or ():
                if not isinstance(call, dict):
                    continue
                fn = call.get("function")
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if not is_mutation(fn.get("name"), args if isinstance(args, dict) else {}):
                    continue
                total += 1
                if isinstance(call.get("id"), str) and call["id"]:
                    pending.add(call["id"])
        if msg["role"] == "tool" and isinstance(msg.get("tool_call_id"), str) and msg["tool_call_id"] in pending:
            matched += 1
            pending.remove(msg["tool_call_id"])
            empty += int(not (msg.get("content") or "").strip())
    return dict(history_mutations=total, history_mutation_results=matched,
                history_empty_mutation_results=empty)

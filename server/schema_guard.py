"""Bounded JSON Schema validation for one generated tool call. No resolver I/O."""
from contextvars import ContextVar
from math import isfinite
import re
from time import monotonic

import regex
from jsonschema import Draft202012Validator, ValidationError, validators
from gemma_engine import tool_audit

# Never pass patternProperties to the stock validator. It uses unbounded
# re.search both directly and via additionalProperties. A nested $schema
# could also switch away from the bounded validator during descend().
_SCALARS = tool_audit._SIMPLE | {"multipleOf", "minContains", "maxContains", "uniqueItems"}
_ARRAYS = {"allOf", "anyOf", "oneOf", "prefixItems"}
_CHILDREN = {"items", "additionalProperties", "contains", "propertyNames", "not"}
_LIMIT = 0.020
_BUDGET = 0.100
_CONTEXT = ContextVar("bounded_schema_checks")


def _compile(source):
    if type(source) is not str or len(source) > 512:
        raise ValueError()
    # Match timeouts do not cover regex compilation. Bound expansion of
    # counted repetitions, including nested ones. Exclude fuzzy matching.
    stripped = re.sub(r"\\.", "", source)
    expansion = 1
    for part in stripped.split("{")[1:]:
        count = re.match(r"([0-9]{1,4})(?:,([0-9]{0,4}))?}", part)
        if not count:
            raise ValueError()
        expansion *= max(1, int(count[2] or count[1]))
        if expansion > 4096:
            raise ValueError()
    # Reject syntax extensions such as recursive subroutines. check_schema
    # also checks the regex format before the first instance is examined.
    re.compile(source)
    return regex.compile(source, regex.VERSION0, cache_pattern=False)


def _inspect(schema, patterns, depth=0):
    if depth > 12:
        raise ValueError()
    if type(schema) is bool:
        return
    if type(schema) is not dict:
        raise ValueError()
    for key, value in schema.items():
        if key in _SCALARS:
            continue
        if key == "pattern":
            if value not in patterns:
                if len(patterns) >= 64:
                    raise ValueError()
                patterns[value] = _compile(value)
            continue
        if key == "properties" and type(value) is dict:
            children = value.values()
        elif key in _ARRAYS and type(value) is list:
            children = value
        elif key in _CHILDREN:
            children = (value,)
        else:
            raise ValueError()
        for child in children:
            _inspect(child, patterns, depth + 1)


def _pattern(validator, source, instance, schema):
    if not validator.is_type(instance, "string"):
        return
    patterns, deadline = _CONTEXT.get()
    time_left = deadline - monotonic()
    if time_left <= 0:
        raise TimeoutError()
    # Raise on timeout, even in an anyOf/not branch. Treating a timeout
    # as an ordinary mismatch can turn an unknown result into acceptance.
    found = patterns[source].search(instance, timeout=min(_LIMIT, time_left))
    if monotonic() > deadline:
        raise TimeoutError()
    if found is None:
        yield ValidationError("pattern mismatch")


def _unique(validator, enabled, instance, schema):
    # Comparisons for arrays of nested JSON objects can be quadratic.
    if enabled and isinstance(instance, list) and len(instance) > 1024:
        raise ValueError()
    yield from Draft202012Validator.VALIDATORS["uniqueItems"](
        validator, enabled, instance, schema
    )


_BOUNDED = validators.extend(
    Draft202012Validator, {"pattern": _pattern, "uniqueItems": _unique}
)


def _is_json(value):
    if type(value) is dict:
        return all(type(k) is str and _is_json(v) for k, v in value.items())
    if type(value) is list:
        return all(_is_json(v) for v in value)
    if type(value) is float:
        return isfinite(value)
    return value is None or type(value) in (str, int, bool)


def validated(schema, args) -> bool:
    """Validate JSON object arguments. Unsupported or indeterminate means false."""
    try:
        if type(args) is not dict or not _is_json(args):
            return False
        if schema is None:
            return not args
        if not _is_json(schema):
            return False
        state = tool_audit.check(schema, args)
        if state in ("valid", "invalid"):
            return state == "valid"
        if state != "unchecked":
            return False
        patterns = {}
        _inspect(schema, patterns)
        Draft202012Validator.check_schema(schema)
        token = _CONTEXT.set((patterns, monotonic() + _BUDGET))
        try:
            return _BOUNDED(schema).is_valid(args)
        finally:
            _CONTEXT.reset(token)
    except Exception:
        return False

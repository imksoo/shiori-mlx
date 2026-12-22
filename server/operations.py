"""Check predictions against caller-specified intent. Never construct calls here."""
from dataclasses import dataclass
import json
from gemma_engine.tool_audit import is_mutation
from gemma_engine.validate_calls import _canonical
from schema_guard import validated


def _duplicates(pairs):
    writes=set()
    for name,encoded in pairs:
        args=json.loads(encoded)
        if not is_mutation(name,args):
            continue
        identity=(name,'args',encoded)
        if identity in writes:
            return True
        writes.add(identity)
    return False


def predictions(reply):
    return [_canonical(c['function']['name'],c['function']['arguments'])
            for c in reply['message'].get('tool_calls',())]


@dataclass(frozen=True)
class Expected:
    """Empty if unspecified. Every supplied plan is checked in full, in order."""
    entries: tuple = ()

    def accepts(self,pairs):
        pairs=tuple(pairs)
        return not _duplicates(pairs) and (not self.entries or self.entries==pairs)


def expected_for(tools, *, provided=None):
    names={t['function']['name']:t['function'].get('parameters') for t in tools or ()}
    if len(names)!=len(tools or ()):
        raise ValueError('duplicate definition')
    if provided is None:
        return Expected()
    if type(provided) is not list or not 1<=len(provided)<=256 or not tools:
        raise ValueError('expected_tool_calls must be a bounded list')
    entries=[]
    for call in provided:
        if type(call) is not dict or set(call)!={'name','arguments'}:
            raise ValueError('expected_tool_calls entry')
        name,args=call['name'],call['arguments']
        if not isinstance(name,str) or name not in names or not validated(names[name],args):
            raise ValueError('invalid expected operation')
        entries.append(_canonical(name,args))
    if _duplicates(entries):
        raise ValueError('conflicting operations')
    return Expected(tuple(entries))

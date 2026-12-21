"""Compare effective function arguments across admission and invocation."""

import json
from hashlib import sha256

from pydantic import TypeAdapter

_VALUE = TypeAdapter(object)


def _encoded(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _typed(value: object) -> object:
    # JSON alone conflates tuples with lists, bytes with strings, and
    # dictionary keys such as 1 and "1". Preserve order for ordered inputs.
    kind = type(value)
    data: object
    if isinstance(value, dict):
        data = [(_typed(k), _typed(v)) for k, v in value.items()]
    elif isinstance(value, (tuple, list)):
        data = [_typed(item) for item in value]
    elif isinstance(value, (set, frozenset)):
        data = sorted((_typed(item) for item in value), key=_encoded)
    elif isinstance(value, bytes):
        data = value.hex()
    elif kind in (int, float, str, bool) or value is None:
        data = value
    else:
        data = _VALUE.dump_python(value, mode="json", warnings="error")
    return (kind.__module__, kind.__qualname__, data)


def argument_key(params: dict[str, object]) -> str:
    """Cover defaults and validator output, including changes invisible in JSON schema."""
    return sha256(_encoded(_typed(params)).encode()).hexdigest()

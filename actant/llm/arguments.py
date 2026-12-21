"""One unambiguous JSON object for a function call, on every storage backend."""

import json
import math
from typing import cast

from actant.core import JSONObject


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def _check_values(value: object) -> None:
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise ValueError("expected text keys")
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("nonfinite number")
        elif isinstance(item, str):
            if "\0" in item:
                raise ValueError("NUL in text")
            item.encode("utf-8")
        elif item is not None and not isinstance(item, (int, float, bool)):
            raise ValueError("invalid JSON field")


def encode_arguments(value: object) -> str:
    """A structured adapter must preserve an explicit object, including an empty one."""
    try:
        if not isinstance(value, dict):
            raise ValueError("missing object")
        # Let the encoder catch cycles before walking the nested values.
        encoded = json.dumps(value, allow_nan=False)
        _check_values(value)
        return encoded
    except (ValueError, TypeError, RecursionError):
        raise ValueError("structured tool arguments must be a JSON object") from None


def parse_arguments(text: str) -> JSONObject:
    """Reject partial objects and ambiguous values before any sibling can run."""
    try:
        if not isinstance(text, str):
            raise ValueError("missing argument text")
        value = json.loads(text, object_pairs_hook=_object)
        if not isinstance(value, dict):
            raise ValueError("expected object")
        _check_values(value)
    except (ValueError, RecursionError):
        raise ValueError(
            "tool arguments must be a complete JSON object with unique fields and finite values"
        ) from None
    return cast(JSONObject, value)

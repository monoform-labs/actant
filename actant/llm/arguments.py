"""One unambiguous JSON object for a function call, on every storage backend."""

import json
from typing import cast

from actant.core import JSONObject
from actant.infra.json_values import check_values, decode_object


def encode_arguments(value: object) -> str:
    """A structured adapter must preserve an explicit object, including an empty one."""
    try:
        if not isinstance(value, dict):
            raise ValueError("missing object")
        # Let the encoder catch cycles before walking the nested values.
        encoded = json.dumps(value, allow_nan=False)
        check_values(value)
        return encoded
    except (ValueError, TypeError, RecursionError):
        raise ValueError("structured tool arguments must be a JSON object") from None


def parse_arguments(text: str) -> JSONObject:
    """Reject partial objects and ambiguous values before any sibling can run."""
    try:
        value = decode_object(text)
    except (ValueError, RecursionError):
        raise ValueError(
            "tool arguments must be a complete JSON object with unique fields and finite values"
        ) from None
    return cast(JSONObject, value)

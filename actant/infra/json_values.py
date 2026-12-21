"""Validate unambiguous JSON objects before dispatch or persistence."""

import json
import math
from hashlib import sha256


def fingerprint(value: object) -> str:
    """Preserve the exact serialization used by existing decision receipts."""
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def check_values(value: object) -> None:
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


def decode_object(text: str) -> dict[str, object]:
    if not isinstance(text, str):
        raise ValueError("missing argument text")
    value = json.loads(text, object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError("expected object")
    check_values(value)
    return value
